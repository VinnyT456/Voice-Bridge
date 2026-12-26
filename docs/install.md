## Install Voice Bridge

| Your computer | Download |
| --- | --- |
| Mac with Apple silicon (M1 or later), macOS 14 or later | the `.dmg` file |
| Windows 10 or 11, 64-bit | the `.exe` file |

Intel Macs and Linux are not supported.

The installers are not signed with a paid developer certificate, so your computer warns
you the first time.

- **macOS:** open the `.dmg` and drag Voice Bridge to Applications. Open it once, close the
  warning, then go to **System Settings → Privacy & Security** and choose **Open Anyway**.
  Voice Bridge has no Dock icon. Look for it in the menu bar.
- **Windows:** run the `.exe`. If SmartScreen appears, choose **More info → Run anyway**.

On first launch the app starts downloading the models it needs, about 1.7 GB for
English–Chinese, so stay online. Watch progress under **Models**. The installed app keeps its models in its own data folder:
`~/Library/Application Support/com.vincent.voicebridge/` on macOS and
`%APPDATA%\\com.vincent.voicebridge\\` on Windows.

The Windows build has been checked automatically but not tried by hand with real audio.

The installers include third-party software, some of it under the GPL. See
`THIRD_PARTY_NOTICES.md`. The Russian voice model, downloaded separately, is for
noncommercial use only.
