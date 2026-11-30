# Security Policy

## Supported versions

Only the latest release on `main` receives fixes.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's private
[security advisory form](https://github.com/tejuaee/Hand-tracker/security/advisories/new)
instead. You should get a reply within 7 days.

## Trust model

Hand-tracker can drive your keyboard, mouse and shell, so keep these in mind:

- **`gestures.yaml` is trusted code.** A `shell` binding runs its `cmd` as you
  (split with `shlex`, executed without a shell, so no pipes or globs). Never load
  a bindings file you haven't read.
- **Commands start disarmed.** Events are only logged until you press `C` or pass
  `--commands`.
- **Trained models are pickles.** `models/gesture_classifier.joblib` is loaded with
  `joblib`, which can execute code. Only load models you trained yourself.
- **No network access** happens at runtime. `scripts/download_model.sh` fetches the
  MediaPipe model from Google's official bucket over HTTPS.
