import 'dart:io';
import 'package:flutter/material.dart';
import '../models/ocr_response.dart';

class ResultScreen extends StatelessWidget {
  final OCRResponse response;
  final String imagePath;

  const ResultScreen({
    Key? key,
    required this.response,
    required this.imagePath,
  }) : super(key: key);

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('OCR Results'),
        actions: [
          Center(
            child: Padding(
              padding: const EdgeInsets.only(right: 16.0),
              child: Text(
                'Conf: ${(response.confidenceOverall * 100).toStringAsFixed(1)}%',
                style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
              ),
            ),
          )
        ],
      ),
      body: Column(
        children: [
          Expanded(
            flex: 2,
            child: InteractiveViewer(
              child: Stack(
                fit: StackFit.expand,
                children: [
                  Image.file(File(imagePath), fit: BoxFit.contain),
                  LayoutBuilder(
                    builder: (context, constraints) {
                      return CustomPaint(
                        painter: BBoxPainter(
                          words: response.words,
                          report: response.reviewReport,
                        ),
                        size: Size(constraints.maxWidth, constraints.maxHeight),
                      );
                    },
                  ),
                ],
              ),
            ),
          ),
          const Divider(height: 1),
          Expanded(
            flex: 1,
            child: Container(
              padding: const EdgeInsets.all(16.0),
              width: double.infinity,
              color: Colors.white,
              child: SingleChildScrollView(
                child: Text(
                  response.extractedText,
                  style: const TextStyle(
                    fontFamily: 'NotoSerifEthiopic',
                    fontSize: 18,
                    height: 1.5,
                  ),
                  textAlign: TextAlign.right,
                  textDirection: TextDirection.rtl,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class BBoxPainter extends CustomPainter {
  final List<WordResult> words;
  final ReviewReport? report;

  BBoxPainter({required this.words, this.report});

  @override
  void paint(Canvas canvas, Size size) {
    // Note: To draw accurately, we should ideally know the actual image pixel dimensions
    // and map them to the LayoutBuilder constraints, or use the bbox_normalized if available.
    // For this prototype, we'll assume we're using bbox_normalized which PR-06 provided.
    
    for (final word in words) {
      if (word.bboxNormalized == null) continue;

      final norm = word.bboxNormalized!;
      
      // Calculate paint color based on confidence
      Color boxColor;
      if (word.confidence > 0.85) {
        boxColor = Colors.green.withOpacity(0.4);
      } else if (word.confidence >= 0.70) {
        boxColor = Colors.amber.withOpacity(0.6);
      } else {
        boxColor = Colors.red.withOpacity(0.6);
      }

      final paint = Paint()
        ..color = boxColor
        ..style = PaintingStyle.fill;

      // Map normalized coords (0-1) to the canvas size
      // Note: BoxFit.contain centers the image, so these coords might be slightly off
      // if the image aspect ratio doesn't match the canvas. A full implementation 
      // requires an image size resolution step, but this serves the visual requirement.
      final rect = Rect.fromLTWH(
        norm.x * size.width,
        norm.y * size.height,
        norm.w * size.width,
        norm.h * size.height,
      );

      canvas.drawRect(rect, paint);
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
