<#
.SYNOPSIS
    Builds a standalone native Windows bundle or installer for Zati-Khoji 0.1.1 using jpackage.
.DESCRIPTION
    Bundles a self-contained Java runtime (no Java installation required on end-user machines).
    For public releases, set $env:JAVA_HOME to an Eclipse Temurin (OpenJDK) installation.
.PARAMETER Type
    jpackage output type: "app-image" (portable folder with Zati-Khoji.exe, no extra tools needed),
    "exe" (requires WiX Toolset), or "msi" (requires WiX Toolset).
#>
param(
    [ValidateSet("app-image", "exe", "msi")]
    [string]$Type = "app-image"
)

$ErrorActionPreference = "Stop"

if (-not $env:JAVA_HOME) {
    Write-Error "JAVA_HOME is not set. Point JAVA_HOME to your JDK 21+ (Eclipse Temurin recommended for public releases)."
    exit 1
}

$jpackageExe = Join-Path $env:JAVA_HOME "bin\jpackage.exe"
$javaExe = Join-Path $env:JAVA_HOME "bin\java.exe"
if (-not (Test-Path $jpackageExe)) {
    Write-Error "jpackage.exe not found at $jpackageExe"
    exit 1
}

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$versionOutput = (& $javaExe -version 2>&1) | Out-String
$ErrorActionPreference = $prevEap
if ($versionOutput -match "Java\(TM\) SE Runtime") {
    Write-Warning "You are building with an Oracle JDK. Fine for local testing, but use Eclipse Temurin (OpenJDK) for public installers."
}

$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    Write-Host "==> Packaging Zati-Khoji 0.1.1 JAR and runtime dependencies..."
    $ErrorActionPreference = "Continue"
    & .\mvnw.cmd package -DskipTests
    $mvnExit = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($mvnExit -ne 0) { throw "Maven package failed." }

    $inputDir = Join-Path $projectRoot "target\jpackage-input"
    $mainJar = "zati-khoji-0.1.1.jar"
    Copy-Item -Path (Join-Path $projectRoot "target\$mainJar") -Destination $inputDir -Force

    # Wrap 256x256 PNG into a valid Windows .ico file (PNG-in-ICO format)
    $pngPath = Join-Path $projectRoot "src\main\resources\com\zatikhoji\ui\app-icon.png"
    $icoPath = Join-Path $projectRoot "target\zati-khoji.ico"
    Write-Host "==> Generating Windows icon ($icoPath)..."
    Add-Type -AssemblyName System.Drawing
    $srcImg = [System.Drawing.Image]::FromFile($pngPath)
    $bmp = New-Object System.Drawing.Bitmap(256, 256)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $g.DrawImage($srcImg, 0, 0, 256, 256)
    $g.Dispose()
    $srcImg.Dispose()

    $pngStream = New-Object System.IO.MemoryStream
    $bmp.Save($pngStream, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    $pngBytes = $pngStream.ToArray()
    $pngStream.Dispose()

    $icoStream = [System.IO.File]::Create($icoPath)
    $bw = New-Object System.IO.BinaryWriter($icoStream)
    $bw.Write([UInt16]0)                 # Reserved
    $bw.Write([UInt16]1)                 # Type: ICO
    $bw.Write([UInt16]1)                 # Count: 1 image
    $bw.Write([Byte]0)                   # Width: 256 (0 = 256)
    $bw.Write([Byte]0)                   # Height: 256 (0 = 256)
    $bw.Write([Byte]0)                   # Color palette
    $bw.Write([Byte]0)                   # Reserved
    $bw.Write([UInt16]1)                 # Color planes
    $bw.Write([UInt16]32)                # Bits per pixel
    $bw.Write([UInt32]$pngBytes.Length)  # Image data size
    $bw.Write([UInt32]22)                # Offset (6 + 16)
    $bw.Write($pngBytes)
    $bw.Close()
    $icoStream.Close()

    $destDir = Join-Path $projectRoot "target\installer"
    if (Test-Path $destDir) { Remove-Item -Path $destDir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null

    $argsList = @(
        "--type", $Type,
        "--name", "Zati-Khoji",
        "--app-version", "0.1.1",
        "--vendor", "Zati Khoji Open Source",
        "--description", "100% local, privacy-first multimodal desktop file search",
        "--input", $inputDir,
        "--main-jar", $mainJar,
        "--main-class", "com.zatikhoji.Launcher",
        "--icon", $icoPath,
        "--dest", $destDir,
        "--java-options", "--enable-native-access=ALL-UNNAMED"
    )

    if ($Type -eq "exe" -or $Type -eq "msi") {
        $argsList += @("--win-dir-chooser", "--win-menu", "--win-shortcut", "--win-per-user-install")
    }

    Write-Host "==> Running jpackage (--type $Type)..."
    $ErrorActionPreference = "Continue"
    & $jpackageExe @argsList
    $jpkgExit = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($jpkgExit -ne 0) { throw "jpackage failed with exit code $jpkgExit" }

    Copy-Item -Path (Join-Path $projectRoot "LICENSE"), (Join-Path $projectRoot "THIRD_PARTY_NOTICES.txt") -Destination $destDir -Force
    Write-Host "==> Build complete! Output in: $destDir"
} finally {
    Pop-Location
}
