# Writes English release notes for a tag from the commit subjects since the previous tag.
param([Parameter(Mandatory = $true)][string]$Tag, [Parameter(Mandatory = $true)][string]$Out)
$prev = git describe --tags --abbrev=0 "$Tag^" 2>$null
$range = if ($prev) { "$prev..$Tag" } else { $Tag }
$subjects = git log $range --no-merges --format="%s" | Where-Object { $_ -notmatch "^Nyxora v\d" }
$lines = @("## What's new", "")
if ($subjects) { $lines += $subjects | ForEach-Object { "- $_" } } else { $lines += "- Maintenance release" }
$lines += @("", "## Install", "",
    "Windows 10/11: download **Nyxora-Setup-$($Tag.TrimStart('v')).exe** and run it. Installed apps update automatically; **Check for updates** in the top bar checks right away.",
    "",
    "macOS 12+: download **Nyxora-$($Tag.TrimStart('v'))-mac-arm64.dmg** (Apple silicon, M1 and newer) or **-mac-x64.dmg** (Intel), open it and drag Nyxora to Applications. The DMGs are added a few minutes after the release by the macOS build. The app is not notarized by Apple, so macOS blocks the first launch: on macOS 15+ click **Open Anyway** in System Settings > Privacy & Security; on macOS 12-14 right-click Nyxora in Applications and choose **Open**; or run ``xattr -dr com.apple.quarantine /Applications/Nyxora.app``. From v0.1.4 on, the Mac app updates itself: it downloads the new version in the background and installs it when you press **Restart now** (or use **Check for updates** in the top bar).",
    "",
    "Android 7+ (preview): download **Nyxora-$($Tag.TrimStart('v'))-android.apk** on your phone and open it (added a few minutes after the release by the Android build). Everything runs on the phone; tap **Quality Pack not installed** to download the AI model (about 67 MB). From v0.1.4 on, the app updates itself: tap **Check for updates** (or the banner) and **Install**, then confirm Android's install prompt; settings and the downloaded model are kept.",
    "",
    "iPhone and iPad, iOS 16.4+ (preview): **Nyxora-$($Tag.TrimStart('v'))-ios-unsigned.ipa** is unsigned, so install it with a sideloading tool such as AltStore or Sideloadly (it signs the app with your own Apple ID). AI separation runs on the device and takes a few minutes per song.",
    "",
    "For studio-grade AI separation on desktop, click **Quality Pack not installed** in the top bar and press **Install** (free, about 3 GB, downloaded once).",
    "",
    "Windows SmartScreen may warn because the installer is not code-signed: choose **More info > Run anyway**.")
# UTF-8 without BOM: a BOM breaks the first Markdown heading on GitHub.
[IO.File]::WriteAllLines($Out, [string[]]$lines, (New-Object System.Text.UTF8Encoding $false))
