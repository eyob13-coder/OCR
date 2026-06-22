class BBox {
  final int x;
  final int y;
  final int w;
  final int h;

  BBox({required this.x, required this.y, required this.w, required this.h});

  factory BBox.fromJson(Map<String, dynamic> json) {
    return BBox(
      x: json['x'] as int,
      y: json['y'] as int,
      w: json['w'] as int,
      h: json['h'] as int,
    );
  }
}

class BBoxNormalized {
  final double x;
  final double y;
  final double w;
  final double h;

  BBoxNormalized({required this.x, required this.y, required this.w, required this.h});

  factory BBoxNormalized.fromJson(Map<String, dynamic> json) {
    return BBoxNormalized(
      x: (json['x'] as num).toDouble(),
      y: (json['y'] as num).toDouble(),
      w: (json['w'] as num).toDouble(),
      h: (json['h'] as num).toDouble(),
    );
  }
}

class WordResult {
  final String text;
  final double confidence;
  final BBox bbox;
  final BBoxNormalized? bboxNormalized;

  WordResult({
    required this.text,
    required this.confidence,
    required this.bbox,
    this.bboxNormalized,
  });

  factory WordResult.fromJson(Map<String, dynamic> json) {
    return WordResult(
      text: json['text'] as String,
      confidence: (json['confidence'] as num).toDouble(),
      bbox: BBox.fromJson(json['bbox']),
      bboxNormalized: json['bbox_normalized'] != null
          ? BBoxNormalized.fromJson(json['bbox_normalized'])
          : null,
    );
  }
}

class ReviewReport {
  final List<BBox> flaggedRegions;

  ReviewReport({required this.flaggedRegions});

  factory ReviewReport.fromJson(Map<String, dynamic> json) {
    var list = json['flagged_regions'] as List? ?? [];
    return ReviewReport(
      flaggedRegions: list.map((e) => BBox.fromJson(e)).toList(),
    );
  }
}

class OCRResponse {
  final String requestId;
  final String extractedText;
  final double confidenceOverall;
  final List<WordResult> words;
  final ReviewReport? reviewReport;

  OCRResponse({
    required this.requestId,
    required this.extractedText,
    required this.confidenceOverall,
    required this.words,
    this.reviewReport,
  });

  factory OCRResponse.fromJson(Map<String, dynamic> json) {
    var wordsList = json['words'] as List? ?? [];
    return OCRResponse(
      requestId: json['request_id'] as String,
      extractedText: json['extracted_text'] as String,
      confidenceOverall: (json['confidence_overall'] as num).toDouble(),
      words: wordsList.map((e) => WordResult.fromJson(e)).toList(),
      reviewReport: json['review_report'] != null
          ? ReviewReport.fromJson(json['review_report'])
          : null,
    );
  }
}
