# ai_camera

A new Flutter project.

## Getting Started

This project is a starting point for a Flutter application.

A few resources to get you started if this is your first Flutter project:

- [Learn Flutter](https://docs.flutter.dev/get-started/learn-flutter)
- [Write your first Flutter app](https://docs.flutter.dev/get-started/codelab)
- [Flutter learning resources](https://docs.flutter.dev/reference/learning-resources)

For help getting started with Flutter development, view the
[online documentation](https://docs.flutter.dev/), which offers tutorials,
samples, guidance on mobile development, and a full API reference.

## Edge object detection (camera)

This sample demonstrates an on-device object detection flow using the camera
image stream and Google ML Kit. It runs inference on the device (edge
computing).

Quick steps to run:

1. Install packages:

```bash
flutter pub get
```

2. Run the app on a device (camera required):

```bash
flutter run
```

Notes:
- This project adds `camera`, `google_mlkit_object_detection` and
	`permission_handler` packages. Plugin APIs may change; if you have
	pub errors, try updating package versions in `pubspec.yaml`.
- On Android, ensure `minSdkVersion >= 21` if your ML Kit package requires it.
- On iOS, a camera usage description was added to `Info.plist`.

Quick test & debugging
1. Get packages and run on a real device (preferred) or an emulator with camera support:

```bash
flutter pub get
flutter run
```

2. When the app runs, point the camera at objects. The app prints detection debug lines to the console when objects are detected. Look for lines like:

```
DETECT: 2 object(s) detected
	bbox=Rect.fromLTRB(10.0, 20.0, 100.0, 200.0) labels=[Person:85%]
```

3. If bounding boxes don't align with the preview:
- Try switching camera (top-right button) to test front/back mapping.
- Lower the detection threshold (bottom slider) to 0% to see unlabeled boxes.
- Run on a physical device; emulators sometimes don't provide a proper camera feed.

4. If install fails on emulator with "not enough space", either uninstall the app with `adb uninstall com.example.ai_camera`, wipe AVD data, or create a new AVD with more storage.

Next steps
- Integrate a TFLite YOLO model for more accurate detections (requires a `.tflite` model).
- Add saving of annotated snapshots to the gallery.
