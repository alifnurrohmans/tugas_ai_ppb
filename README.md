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
