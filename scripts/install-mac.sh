#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Zati-Khoji — One-Step macOS Installer Script
# Builds a native Zati-Khoji.app locally on Apple Silicon or Intel Macs and
# installs it into ~/Applications (no admin password or Gatekeeper bypass needed).
# ==============================================================================

REPO_URL="https://github.com/waqas-badar/zati-khoji.git"
SRC_DIR="$HOME/zati-khoji"
APP_DEST="$HOME/Applications/Zati-Khoji.app"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Error: This script is intended for macOS only."
    exit 1
fi

echo "==> Zati-Khoji macOS Installer"

# Ensure Homebrew is on PATH if installed in standard Apple Silicon / Intel locations
if [[ -x "/opt/homebrew/bin/brew" ]]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
elif [[ -x "/usr/local/bin/brew" ]]; then
    eval "$(/usr/local/bin/brew shellenv)"
fi

# 1. Check for git
if ! command -v git >/dev/null 2>&1; then
    echo "Error: 'git' is required. Install Xcode Command Line Tools by running:"
    echo "  xcode-select --install"
    exit 1
fi

# 2. Find or install Java 21+ (Eclipse Temurin)
find_java21() {
    /usr/libexec/java_home -v 21+ 2>/dev/null || true
}

JAVA_HOME="$(find_java21)"
if [[ -z "$JAVA_HOME" ]]; then
    echo "==> Java 21+ not found."
    if command -v brew >/dev/null 2>&1; then
        echo "==> Installing Eclipse Temurin 21 via Homebrew..."
        brew install --cask temurin@21
        JAVA_HOME="$(find_java21)"
    fi
fi

if [[ -z "$JAVA_HOME" || ! -x "$JAVA_HOME/bin/jpackage" ]]; then
    echo "Error: JDK 21+ with jpackage is required."
    echo "Please install Eclipse Temurin 21 from:"
    echo "  https://adoptium.net/temurin/releases/?os=mac&version=21"
    echo "Then re-run this script."
    exit 1
fi

export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"
echo "==> Using JAVA_HOME: $JAVA_HOME"

# 3. Clone or update repository
if [[ -d "$SRC_DIR/.git" ]]; then
    echo "==> Updating existing repository in $SRC_DIR..."
    git -C "$SRC_DIR" pull --ff-only
else
    echo "==> Cloning Zati-Khoji into $SRC_DIR..."
    git clone "$REPO_URL" "$SRC_DIR"
fi

cd "$SRC_DIR"
chmod +x ./mvnw

# 4. Build JAR and runtime dependencies
echo "==> Building Zati-Khoji with Maven (first build downloads dependencies)..."
./mvnw package -DskipTests

MAIN_JAR_PATH="$(ls target/zati-khoji-*.jar 2>/dev/null | grep -v 'original-' | head -n 1 || true)"
if [[ -z "$MAIN_JAR_PATH" ]]; then
    echo "Error: Could not find built zati-khoji JAR in target/."
    exit 1
fi
MAIN_JAR="$(basename "$MAIN_JAR_PATH")"
APP_VERSION="${MAIN_JAR#zati-khoji-}"
APP_VERSION="${APP_VERSION%.jar}"

INPUT_DIR="$SRC_DIR/target/jpackage-input"
cp -f "$MAIN_JAR_PATH" "$INPUT_DIR/$MAIN_JAR"

# 5. Convert PNG icon to macOS .icns
PNG_ICON="$SRC_DIR/src/main/resources/com/zatikhoji/ui/app-icon.png"
ICONSET_DIR="$SRC_DIR/target/zati-khoji.iconset"
ICNS_ICON="$SRC_DIR/target/zati-khoji.icns"

rm -rf "$ICONSET_DIR" "$ICNS_ICON"
mkdir -p "$ICONSET_DIR"
echo "==> Generating macOS app icon..."
sips -z 16 16     "$PNG_ICON" --out "$ICONSET_DIR/icon_16x16.png"      >/dev/null
sips -z 32 32     "$PNG_ICON" --out "$ICONSET_DIR/icon_16x16@2x.png"   >/dev/null
sips -z 32 32     "$PNG_ICON" --out "$ICONSET_DIR/icon_32x32.png"      >/dev/null
sips -z 64 64     "$PNG_ICON" --out "$ICONSET_DIR/icon_32x32@2x.png"   >/dev/null
sips -z 128 128   "$PNG_ICON" --out "$ICONSET_DIR/icon_128x128.png"    >/dev/null
sips -z 256 256   "$PNG_ICON" --out "$ICONSET_DIR/icon_128x128@2x.png" >/dev/null
sips -z 256 256   "$PNG_ICON" --out "$ICONSET_DIR/icon_256x256.png"    >/dev/null
sips -z 512 512   "$PNG_ICON" --out "$ICONSET_DIR/icon_256x256@2x.png" >/dev/null
sips -z 512 512   "$PNG_ICON" --out "$ICONSET_DIR/icon_512x512.png"    >/dev/null
sips -z 1024 1024 "$PNG_ICON" --out "$ICONSET_DIR/icon_512x512@2x.png" >/dev/null
iconutil -c icns "$ICONSET_DIR" -o "$ICNS_ICON"
rm -rf "$ICONSET_DIR"

# 6. Build native macOS Zati-Khoji.app bundle
DEST_DIR="$SRC_DIR/target/installer"
rm -rf "$DEST_DIR"
mkdir -p "$DEST_DIR"

# macOS jpackage requires major version >= 1 in Info.plist
MAC_APP_VER="$APP_VERSION"
if [[ "$MAC_APP_VER" == 0.* ]]; then
    MAC_APP_VER="1.${MAC_APP_VER#0.}"
fi

echo "==> Packaging native macOS app (Zati-Khoji $APP_VERSION)..."
jpackage \
    --type app-image \
    --name "Zati-Khoji" \
    --app-version "$MAC_APP_VER" \
    --vendor "Zati Khoji Open Source" \
    --description "100% local, privacy-first multimodal desktop file search" \
    --input "$INPUT_DIR" \
    --main-jar "$MAIN_JAR" \
    --main-class "com.zatikhoji.Launcher" \
    --icon "$ICNS_ICON" \
    --dest "$DEST_DIR" \
    --java-options "--enable-native-access=ALL-UNNAMED"

# 7. Install into ~/Applications and launch
mkdir -p "$HOME/Applications"
rm -rf "$APP_DEST"
cp -R "$DEST_DIR/Zati-Khoji.app" "$APP_DEST"

echo ""
echo "==> Done! Installed to: $APP_DEST"
echo "==> Launching Zati-Khoji..."
open "$APP_DEST"
