import 'dart:io';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;

class ImageProcessingService {
  /// Pre-processes an image file in a background isolate.
  /// Applies grayscale, thresholding, and optional deskewing.
  static Future<File> preprocessImage(File inputFile) async {
    final processedBytes = await compute(_processImageData, inputFile.readAsBytesSync());
    final tempDir = inputFile.parent;
    final outputFile = File('${tempDir.path}/processed_${DateTime.now().millisecondsSinceEpoch}.jpg');
    await outputFile.writeAsBytes(processedBytes);
    return outputFile;
  }

  static List<int> _processImageData(List<int> bytes) {
    // Decode image
    final image = img.decodeImage(Uint8List.fromList(bytes));
    if (image == null) throw Exception("Failed to decode image");

    // 1. Grayscale
    final grayscale = img.grayscale(image);

    // 2. Thresholding (simple luminance threshold here for pure Dart speed,
    // though the 'image' package has some advanced options).
    // Using luminance > 128 as white, else black.
    final thresholded = img.luminanceThreshold(grayscale, threshold: 0.5);

    // 3. Deskew - image package doesn't have a built-in fast deskew yet, 
    // so we skip the expensive rotation estimation in pure Dart to keep UI responsive.
    // If we used opencv_dart it would be fast. For pure dart, we skip it.

    // Re-encode to JPEG for smaller upload size
    return img.encodeJpg(thresholded, quality: 85);
  }
}
