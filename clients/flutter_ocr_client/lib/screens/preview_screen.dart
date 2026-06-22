import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import '../providers/providers.dart';
import 'result_screen.dart';

class PreviewScreen extends ConsumerWidget {
  final String imagePath;

  const PreviewScreen({Key? key, required this.imagePath}) : super(key: key);

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final uploadState = ref.watch(uploadStateProvider);

    ref.listen(uploadStateProvider, (previous, next) {
      if (next is AsyncData && next.value != null) {
        // Success
        Navigator.pushReplacement(
          context,
          MaterialPageRoute(
            builder: (context) => ResultScreen(
              response: next.value!,
              imagePath: imagePath,
            ),
          ),
        );
      } else if (next is AsyncError) {
        // Fallback to offline queue
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text(next.error.toString())),
        );
        Navigator.pop(context);
      }
    });

    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: const Text('Review Scan'),
        backgroundColor: Colors.transparent,
      ),
      body: Stack(
        children: [
          Positioned.fill(
            child: InteractiveViewer(
              child: Image.file(File(imagePath), fit: BoxFit.contain),
            ),
          ),
          if (uploadState.isLoading)
            Positioned.fill(
              child: Container(
                color: Colors.black54,
                child: const Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      CircularProgressIndicator(),
                      SizedBox(height: 16),
                      Text('Processing Image...', style: TextStyle(color: Colors.white)),
                    ],
                  ),
                ),
              ),
            ),
        ],
      ),
      bottomNavigationBar: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16.0),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.spaceEvenly,
            children: [
              TextButton(
                onPressed: uploadState.isLoading ? null : () => Navigator.pop(context),
                child: const Text('RETAKE', style: TextStyle(color: Colors.white, fontSize: 18)),
              ),
              ElevatedButton(
                onPressed: uploadState.isLoading
                    ? null
                    : () {
                        ref.read(uploadStateProvider.notifier).processAndUploadImage(File(imagePath));
                      },
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.blueGrey,
                  padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 12),
                ),
                child: const Text('PROCESS', style: TextStyle(fontSize: 18)),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
