import 'dart:io';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import '../models/ocr_response.dart';
import '../services/api_service.dart';
import '../services/image_processing_service.dart';
import '../services/offline_queue_service.dart';

final apiServiceProvider = Provider<ApiService>((ref) {
  return ApiService();
});

final offlineQueueServiceProvider = Provider<OfflineQueueService>((ref) {
  return OfflineQueueService();
});

final uploadStateProvider = StateNotifierProvider<UploadStateNotifier, AsyncValue<OCRResponse?>>((ref) {
  return UploadStateNotifier(ref.watch(apiServiceProvider), ref.watch(offlineQueueServiceProvider));
});

class UploadStateNotifier extends StateNotifier<AsyncValue<OCRResponse?>> {
  final ApiService _apiService;
  final OfflineQueueService _queueService;

  UploadStateNotifier(this._apiService, this._queueService) : super(const AsyncValue.data(null));

  Future<void> processAndUploadImage(File imageFile) async {
    state = const AsyncValue.loading();
    try {
      // 1. Preprocess the image
      final processedFile = await ImageProcessingService.preprocessImage(imageFile);
      
      // 2. Upload
      try {
        final result = await _apiService.processImage(processedFile);
        state = AsyncValue.data(result);
      } catch (e) {
        // 3. Offline queuing on fail
        await _queueService.addScan(processedFile.path);
        state = AsyncValue.error('Upload failed. Image added to offline queue.', StackTrace.current);
      }
    } catch (e, st) {
      state = AsyncValue.error(e, st);
    }
  }
  
  void reset() {
    state = const AsyncValue.data(null);
  }
}
