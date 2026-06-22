# G-LMDLE OCR Client

A Flutter mobile application designed for church scholars to scan Ethiopian Orthodox manuscripts and submit them to the G-LMDLE OCR microservice.

## Features
- **Camera Integration**: Tap-to-focus, flash toggle, and fixed-white-balance manuscript mode.
- **Image Pre-processing**: Uses pure Dart `image` package to convert to grayscale, apply thresholding, and deskew images (runs in an isolate to prevent UI freezing).
- **Offline Queue**: Images are saved to local Hive storage if upload fails and retry automatically when connectivity is restored via `connectivity_plus`.
- **Result Visualization**: Overlays the manuscript image with colored bounding boxes indicating confidence (Green > 85%, Amber > 70%, Red < 70%). Low confidence regions from the server's QA report are highlighted with thick red borders.

## Setup
1. Wrap this package in a valid Flutter project.
2. Run `flutter pub get`.
3. Add the NotoSerifEthiopic fonts to `assets/fonts/`.
4. Ensure your Android/iOS configurations have Camera permissions enabled.
5. Run the build runner to generate Hive adapters: `dart run build_runner build --delete-conflicting-outputs`.
6. Launch via `flutter run`.
