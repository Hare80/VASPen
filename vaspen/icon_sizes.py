"""Physical pixels shared by the Windows executable, Qt and release builder."""

# Windows title, taskbar and large shell slots are 16, 24 and 32 logical
# pixels. Keep native representations at common display scales, plus the
# large Explorer thumbnail. No Qt or imaging import on the startup path.
APP_ICON_SIZES = (
    16, 20, 24, 28, 30, 32, 36, 40, 42, 44, 48, 54,
    56, 60, 64, 66, 72, 80, 84, 88, 96, 112, 128, 256,
)
