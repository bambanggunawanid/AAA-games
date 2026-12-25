# Duskline on Android

One file, `duskline.apk`, holds the whole game. It runs without internet and without a server, on phones and tablets from Android 8 on.

## Put it on a phone

1. Get the file onto the phone: send it to yourself in a chat, by mail, through a cloud folder or over a cable.
2. Tap it. Android asks once whether this app (your chat, browser or file manager) may install others: **Settings**, **Allow from this source**, back.
3. **Install**. Play Protect may add that it does not know the app. That is true, because it does not come from the store: **More details**, **Install anyway**.

With a cable and a computer: switch on USB debugging on the phone (tap **Build number** in Settings, About phone seven times, then System, Developer options), then

```bash
adb install -r dist-android/duskline.apk
```

A newer APK installs over the old one. Name, best time and riders stay.

## Build it

```bash
npm install
npm run android                 # with the Android SDK that ANDROID_HOME points to
npm run android -- --docker     # without an SDK: takes the one in a Docker image (3 GB, once)
```

The result is `dist-android/duskline.apk`. The first time takes a few minutes, because all pictures are made small for phones; after that about half a minute.

* **With the SDK** it needs a JDK 17 or newer, build tools 35 or newer and platform 36: `sdkmanager 'platforms;android-36' 'build-tools;36.0.0'`.
* **On GitHub:** Actions, **Android**, **Run workflow**. The APK lies at the end of the run's page.
* **In Android Studio:** run `npm run android:game` once, then open this folder `android/`. After changes to the game run it again.

`android/build.sh` is the short way without Gradle; its first lines say what can be set. `--lint` adds Android's own checks. `DEBUGGABLE=1` makes an app that Chrome on a computer can look into (`chrome://inspect`).

## How it works

The app is one window with a web view that shows the game out of the APK, at the address `https://appassets.androidplatform.net/`, which is reserved for that. **This address must never change:** what players have saved belongs to it.

| | |
|---|---|
| `MainActivity.java` | the window: full screen, camera cutout, back button, coming and going, starting again when the phone runs out of memory, another way of drawing after its graphics driver has stumbled |
| `App.java` | what the page may ask of the phone (`DusklineApp` in JavaScript, the other end is `src/app/host.ts`): vibration, refresh rate, sharing, clips for the gallery |
| `Site.java` | which file an address means. Tested without a phone: `npx vitest run tests/android` |
| `Clips.java` | saves filmed clips in Movies/Duskline |
| `Extra.java` | the place for more bridges, see `extras()` in `MainActivity.java` |
| `tools/build-phone.mjs` | the game and its assets as phones need them: smaller pictures, one kind of sound |
| `tools/icons.mjs` | draws all icons out of `src/ui/icon.svg` |
| `tools/phone.mjs` | looks at every screen in the sizes of phones and says what does not fit |
| `tools/app.mjs` | plays the packed game with several fingers, by the rules of the app, without a phone |

The picture comes from "Android System WebView", a part of Android that the Play Store updates. The game needs version 111 (2023) or newer and says so when it is older. It draws with WebGPU where the web view offers it and with WebGL 2 everywhere else, always the light way.

## Keys

Every APK is signed, and a phone only takes an update that is signed with the same key. `debug.keystore` lies in the repository on purpose: so every APK replaces the one before, no matter who has built it. But everybody who can read the repository can also sign with it. That is fine among friends and not for the store.

**A key of your own**, for the Play Store:

```bash
keytool -genkeypair -v -keystore ~/duskline.jks -alias duskline -keyalg RSA -keysize 4096 -validity 10000
```

Keep the file and its password in two safe places. **Never put them into the repository.** Then, before a build:

```bash
export DUSKLINE_KEYSTORE=~/duskline.jks DUSKLINE_KEYSTORE_PASSWORD='...' DUSKLINE_KEY_ALIAS=duskline
```

`npm run android` and Gradle both take the key from there. An app that was signed with the old key has to be removed from a phone first, and what was saved goes with it.

## Later: the Play Store

1. The store wants a bundle instead of an APK. With the key set as above:

   ```bash
   npm run android:game && cd android && ./gradlew bundleRelease
   ```

   The result is `android/app/build/outputs/bundle/release/app-release.aab`.
2. Open an account in the [Play Console](https://play.google.com/console) (a fee, once), create the app as a **game** and upload the bundle. Leave **Play App Signing** on: then a lost key can be replaced.
3. The Console asks for an icon (`public/icons/icon-512.png`), pictures, a text, an age rating and a privacy policy. The game itself collects nothing. New private accounts first have to run a closed test with a few testers.
4. Every upload needs a higher version code. It grows by itself: minutes since 2026. The version that people see comes from `package.json`.
5. Once a year Google asks for a newer target version. It stands in `android/build.sh` and `android/app/build.gradle`, now 36. From 37 on, rooms on the same Wi-Fi also need the permission `ACCESS_LOCAL_NETWORK`.
