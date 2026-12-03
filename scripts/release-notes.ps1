# Writes English release notes for a tag from the commit subjects since the previous tag.
param([Parameter(Mandatory = $true)][string]$Tag, [Parameter(Mandatory = $true)][string]$Out)
$prev = git describe --tags --abbrev=0 "$Tag^" 2>$null
$range = if ($prev) { "$prev..$Tag" } else { $Tag }
$subjects = git log $range --no-merges --format="%s" | Where-Object { $_ -notmatch "^Nyxora v\d" }
$lines = @("## What's new", "")
if ($subjects) { $lines += $subjects | ForEach-Object { "- $_" } } else { $lines += "- Maintenance release" }
$lines += @("", "## Install", "",
    "Windows 10/11: download **Nyxora-Setup-$($Tag.TrimStart('v')).exe** and run it. Installed apps update automatically.",
    "",
    "For studio-grade AI separation, click **Quality Pack not installed** in the top bar and press **Install** (free, about 3 GB, downloaded once).",
    "",
    "Windows SmartScreen may warn because the installer is not code-signed: choose **More info > Run anyway**.")
# UTF-8 without BOM: a BOM breaks the first Markdown heading on GitHub.
[IO.File]::WriteAllLines($Out, [string[]]$lines, (New-Object System.Text.UTF8Encoding $false))
