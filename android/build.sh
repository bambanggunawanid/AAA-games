#!/usr/bin/env bash
# Builds dist-android/duskline.apk with the tools of the Android SDK alone: no Gradle, nothing to download.
# The game has to be there first:  npm run android:game      (npm run android does both)
#
#   android/build.sh             with the SDK that ANDROID_HOME points to
#   android/build.sh --docker    with the SDK in a Docker image, for a machine that has no SDK (3 GB, downloaded once)
#   android/build.sh --lint      also runs Android's own checks, for example whether a call exists on Android 8; may stand beside --docker
#
# What can be set from outside:
#   DUSKLINE_KEYSTORE            file with a key of your own, for the Play Store; without it the APK is signed with debug.keystore
#   DUSKLINE_KEYSTORE_PASSWORD, DUSKLINE_KEY_ALIAS, DUSKLINE_KEY_PASSWORD
#   VERSION_CODE                 a number that has to grow from build to build; by itself it is the minutes since 2026
#   DEBUGGABLE=1                 lets Chrome on a computer look into the running app (chrome://inspect)
#   BUILD_TOOLS, PLATFORM        versions of the SDK's parts, for example 36.0.0 and 36
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; root="$(dirname "$here")"; out="$root/dist-android"; work="$out/work"; main="$here/app/src/main"
id=id.bambanggunawan.duskline min=26 target=36
fail() { echo "$*" >&2; exit 1; }
docker='' lint=''
for a in "$@"; do case "$a" in --docker) docker=1 ;; --lint) lint=1 ;; *) fail "What is $a? There are --docker and --lint." ;; esac; done

[ -f "$out/assets/www/index.html" ] || fail 'The game is not built yet. Run "npm run android:game" first.'

if [ -n "$docker" ]; then
  image="${ANDROID_IMAGE:-cimg/android:2025.12}" key=()
  if [ -n "${DUSKLINE_KEYSTORE:-}" ]; then key=(-v "$(realpath "$DUSKLINE_KEYSTORE")":/key.jks:ro -e DUSKLINE_KEYSTORE=/key.jks -e DUSKLINE_KEYSTORE_PASSWORD -e DUSKLINE_KEY_ALIAS -e DUSKLINE_KEY_PASSWORD); fi
  # the SDK in the image belongs to a user of its own; what is made belongs to whoever has called this
  exec docker run --rm --platform linux/amd64 -u 0 -v "$root":/duskline ${key[@]+"${key[@]}"} -e VERSION_CODE -e DEBUGGABLE -e BUILD_TOOLS -e PLATFORM "$image" \
    bash -c 'export ANDROID_HOME="${ANDROID_HOME:-/home/circleci/android-sdk}"; /duskline/android/build.sh $2; code=$?; chown -R "$1" /duskline/dist-android; exit $code' build "$(id -u):$(id -g)" "${lint:+--lint}"
fi

# --- the parts of the SDK: the newest ones that are no previews
sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
for d in "$sdk" "$HOME/Android/Sdk" "$HOME/Library/Android/sdk" /usr/local/lib/android/sdk; do if [ -n "$d" ] && [ -d "$d/build-tools" ]; then sdk="$d"; break; fi; done
[ -n "$sdk" ] && [ -d "$sdk/build-tools" ] || fail 'No Android SDK here. Set ANDROID_HOME, or use Docker: android/build.sh --docker'
version="${BUILD_TOOLS:-$(for d in "$sdk"/build-tools/*; do basename "$d"; done | grep -E '^[0-9.]+$' | sort -V | tail -1)}"; tools="$sdk/build-tools/$version"; jar="$sdk/platforms/android-${PLATFORM:-$target}/android.jar"
[ -x "$tools/aapt2" ] || fail "The SDK has no build tools. Install them: sdkmanager 'build-tools;36.0.0'"
[ -f "$jar" ] || fail "The SDK has no Android $target. Install it: sdkmanager 'platforms;android-$target'"
command -v javac >/dev/null || fail 'javac is missing: a JDK 17 or newer is needed.'

# --- resources, manifest and the game
name="$(sed -n 's/^  "version": *"\([^"]*\)".*/\1/p' "$root/package.json")"; code="${VERSION_CODE:-$((($(date +%s) - 1767225600) / 60))}"
rm -rf "$work"; mkdir -p "$work/classes" "$work/dex"
echo "Duskline $name ($code), build tools $version"
"$tools/aapt2" compile --dir "$main/res" -o "$work/res.zip"
# Gradle knows the package from build.gradle and does not want it in the manifest, aapt2 needs it there
sed "s/<manifest /<manifest package=\"$id\" /" "$main/AndroidManifest.xml" > "$work/AndroidManifest.xml"
# pictures and sound are packed already; models, lists and the program get about half as large
"$tools/aapt2" link -o "$work/base.apk" -I "$jar" --manifest "$work/AndroidManifest.xml" --java "$work/gen" -A "$out/assets" --auto-add-overlay \
  --min-sdk-version "$min" --target-sdk-version "$target" --version-name "$name" --version-code "$code" ${DEBUGGABLE:+--debug-mode} -0 webp -0 jpg -0 png -0 ogg -0 woff2 "$work/res.zip"

# --- the program around it
find "$main/java" "$work/gen" -name '*.java' > "$work/sources"; sed 's/.*/"&"/' "$work/sources" > "$work/quoted"
javac --release 17 -encoding UTF-8 -Xlint:all,-options,-serial,-processing,-classfile -cp "$jar" -d "$work/classes" "@$work/quoted"
jar --create --file "$work/classes.jar" -C "$work/classes" .
"$tools/d8" --release --min-api "$min" --lib "$jar" --output "$work/dex" "$work/classes.jar"
if command -v zip >/dev/null; then (cd "$work/dex" && zip -q -X ../base.apk classes*.dex); else jar --update --file "$work/base.apk" --no-manifest -C "$work/dex" classes.dex; fi

# --- Android's own checks
check="$sdk/cmdline-tools/latest/bin/lint"
if [ -n "$lint" ] && [ ! -x "$check" ]; then echo 'The SDK has no lint, so nothing is checked. It comes with: sdkmanager "cmdline-tools;latest"' >&2
elif [ -n "$lint" ]; then
  sed "s/<application/<uses-sdk android:minSdkVersion=\"$min\" android:targetSdkVersion=\"$target\" \/> &/" "$work/AndroidManifest.xml" > "$work/checked.xml"
  { echo "<project><sdk dir=\"$sdk\"/><root dir=\"$here/app\"/><module name=\"app\" android=\"true\" library=\"false\" compile-sdk-version=\"$target\"><manifest file=\"$work/checked.xml\"/>"
    while read -r f; do echo "<src file=\"$f\"/>"; done < "$work/sources"; find "$main/res" -type f | while read -r f; do echo "<resource file=\"$f\"/>"; done; echo '</module></project>'; } > "$work/project.xml"
  "$check" --offline --exitcode --quiet --disable UnusedAttribute,DiscouragedApi,VectorRaster,MissingVersion --text stdout --project "$work/project.xml" || fail 'Android has something to say about that, see above.'
fi

# --- lined up and signed
apk="$out/duskline.apk"; "$tools/zipalign" -f -p 4 "$work/base.apk" "$work/aligned.apk"
if [ -n "${DUSKLINE_KEYSTORE:-}" ]; then
  : "${DUSKLINE_KEYSTORE_PASSWORD:?is missing}" "${DUSKLINE_KEY_ALIAS:?is missing}"; export DUSKLINE_KEYSTORE_PASSWORD DUSKLINE_KEY_PASSWORD="${DUSKLINE_KEY_PASSWORD:-$DUSKLINE_KEYSTORE_PASSWORD}"
  sign=(--ks "$DUSKLINE_KEYSTORE" --ks-key-alias "$DUSKLINE_KEY_ALIAS" --ks-pass env:DUSKLINE_KEYSTORE_PASSWORD --key-pass env:DUSKLINE_KEY_PASSWORD)
else sign=(--ks "$here/debug.keystore" --ks-key-alias androiddebugkey --ks-pass pass:android --key-pass pass:android); fi
"$tools/apksigner" sign "${sign[@]}" --v1-signing-enabled false --v4-signing-enabled false --out "$apk" "$work/aligned.apk"
"$tools/apksigner" verify "$apk"
rm -rf "$work"
echo "$apk, $(($(wc -c < "$apk") / 1048576)) MB"
