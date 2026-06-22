import 'dart:async';
import 'dart:io';
import 'package:connectivity_plus/connectivity_plus.dart';
import 'package:flutter/foundation.dart';
import 'package:hive/hive.dart';
import '../models/pending_scan.dart';
import 'api_service.dart';

class OfflineQueueService {
  static const String _boxName = 'pending_scans';
  final ApiService _apiService = ApiService();
  late Box<PendingScan> _box;
  StreamSubscription? _connectivitySubscription;
  bool _isProcessing = false;

  Future<void> init() async {
    _box = await Hive.openBox<PendingScan>(_boxName);
    
    _connectivitySubscription = Connectivity().onConnectivityChanged.listen((results) {
      // Results is a list in newer versions of connectivity_plus
      if (results.any((r) => r != ConnectivityResult.none)) {
        _processQueue();
      }
    });
  }

  void dispose() {
    _connectivitySubscription?.cancel();
  }

  Future<void> addScan(String imagePath) async {
    final scan = PendingScan(
      id: DateTime.now().millisecondsSinceEpoch.toString(),
      imagePath: imagePath,
      capturedAt: DateTime.now(),
    );
    await _box.put(scan.id, scan);
    
    final connectivity = await Connectivity().checkConnectivity();
    if (connectivity.any((r) => r != ConnectivityResult.none)) {
      _processQueue();
    }
  }

  Future<void> _processQueue() async {
    if (_isProcessing || _box.isEmpty) return;
    _isProcessing = true;

    try {
      final keys = _box.keys.toList();
      for (var key in keys) {
        final scan = _box.get(key);
        if (scan == null) continue;

        if (scan.retryCount >= 3) {
          // Max retries reached, delete it or keep it marked as failed
          await _box.delete(key);
          continue;
        }

        try {
          final file = File(scan.imagePath);
          if (await file.exists()) {
            await _apiService.processImage(file);
            // On success, delete the file and the queue item
            await file.delete();
            await _box.delete(key);
          } else {
            // File missing, remove from queue
            await _box.delete(key);
          }
        } catch (e) {
          debugPrint('Failed to process offline scan ${scan.id}: $e');
          scan.retryCount++;
          await scan.save();
        }
      }
    } finally {
      _isProcessing = false;
    }
  }
}
