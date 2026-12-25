# Duskline on Android

One file, `duskline.apk`, holds the whole game. It runs without internet and without a server, on phones and tablets from Android 8 on.

## Put it on a phone

1. Get the file onto the phone: send it to yourself in a chat, through a cloud folder or over a cable. It has about 70 MB, which is too much for most mails.
2. Tap it. Android asks once whether this app (your chat, browser or file manager) may install others: **Settings**, **Allow from this source**, back. Newer Samsung devices may refuse all the same: then switch off **Auto Blocker** (Settings, Security and privacy) for the moment of installing, and again for every update.
3. **Install**. Play Protect may add that it does not know the app. That is true, because it does not come from the store: **More details**, **Install anyway**.

With a cable and a computer: switch on USB debugging on the phone (tap **Build number** in Settings, About phone seven times, then System, Developer options), then

```bash
adb install -r dist-android/duskline.apk
```

A newer APK installs over the old one, as long as both are signed with the same key. Name, best time and riders stay.

**Before it goes to friends**, please read [the next part](#before-it-goes-to-friends): from 2027 on Android asks who has made an app.

## Ride together

Nobody needs a server for that. All phones join the same Wi-Fi, or the hotspot of one of them, which works without any internet too.

1. One phone: **Ride with friends**, **Open a room on this phone**. The app has to stay on the screen there, because this phone is the server now.
2. The others: **Ride with friends**. The room appears by itself.
3. Friends without the app, on a laptop or an iPhone, type the address that the lobby shows into their browser. They get the whole game from that phone.

Hotels, schools and some guest networks keep devices apart. Then the hotspot of the phone with the room helps. For friends far away the game needs a server on the internet, see [`deploy/README.md`](../deploy/README.md); its address can be typed in on the same screen.

## Before it goes to friends

Android is changing who may hand out apps. It concerns every phone and tablet with Google's services, from Android 8 on:

* **Since 30 September 2026** some app stores in Brazil, Indonesia, Singapore and Thailand only offer apps of registered developers. An APK that you send to somebody is [not affected yet](https://developer.android.com/developer-verification/guides/faq). Another page of Google's sounds stricter about these four countries, so should a phone there refuse the APK, the two ways below are the way in.
* **During 2027** the rule comes to all countries and to every way of installing. An app that nobody has registered can then only be installed or updated
  * **with `adb`** and a cable, as above. Nothing changes there.
  * or after the owner of the phone has gone once through what Google calls the **advanced flow**: switch on developer mode, say that nobody is urging you, restart the phone, wait a day, confirm. It then holds for a week or for good, as they choose.

So for your friends the steps above work today and may stop working next year. Two things keep it simple:

1. **Sign with a key of your own from the first APK that you give away**, see [Keys](#keys). A phone only takes updates that carry the same key. If you change it later, everybody has to remove the app first, and what was saved goes with it.
2. **Register the app**, which joins its name, `id.bambanggunawan.duskline`, to you and to your key. This is done in the [Android Developer Console](https://developer.android.com/developer-verification/guides/android-developer-console):
   * A [limited distribution account](https://developer.android.com/developer-verification/guides/limited-distribution) is free, needs no identity card and is enough for **50 devices**. It asks for a Google account with 2-step verification and for your name and address. The owners of the devices agree by a link or a QR code.
   * For more devices there is the full account (25 dollars, once, with an identity document), or the [Play Console](#later-the-play-store) if the game is going to the store anyway.
   * The console asks for the fingerprint of the key. `keytool -list -v -keystore ~/duskline.jks -alias duskline` shows it as *SHA256*.
   * As a proof that the key is yours it may give you a small file for the app's *assets* folder. Put it into `dist-android/assets/`, run `android/build.sh` with your key and upload that APK.

`debug.keystore` from this repository is no key to register: everybody who can read the repository has it. The rules above are those of December 2026; [Google's page](https://developer.android.com/developer-verification) says how they stand today.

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
| `MainActivity.java` | the window: full screen, camera cutout, back button, coming and going, starting again with the picture *Least* when the phone runs out of memory, another way of drawing after its graphics driver has stumbled |
| `App.java` | what the page may ask of the phone (`DusklineApp` in JavaScript, the other end is `src/app/host.ts`): vibration, refresh rate, sharing, clips for the gallery |
| `Site.java` | which file an address means. Tested without a phone: `npx vitest run tests/android` |
| `Sound.java` | shares the speaker with other apps: silence in a call, quieter while somebody says the way, other music stops while the game plays its own |
| `Clips.java` | saves filmed clips in Movies/Duskline |
| `Extra.java` | the place for more bridges, see `extras()` in `MainActivity.java` |
| `Nearby.java`, `Bridge.java`, `RoomServer.java` and the small files beside them | rooms on this phone and on others in the same Wi-Fi, the Java twin of `server/`. Tested without a phone: `npm run test:phone` and `node tools/nearby.mjs` |
| `tools/build-phone.mjs` | the game and its assets as phones need them: smaller pictures; the sound as Opus, and as MP3 for older iPhones of friends |
| `tools/icons.mjs` | draws all icons out of `src/ui/icon.svg` |
| `tools/phone.mjs` | looks at every screen in the sizes of phones and says what does not fit |
| `tools/app.mjs` | plays the packed game with several fingers, by the rules of the app, without a phone |

The picture comes from "Android System WebView", a part of Android that the Play Store updates. The game needs version 111 (2023) or newer and says so when it is older. It draws with WebGPU where the web view offers it and with WebGL 2 everywhere else, always the light way.

## Keys

Every APK is signed, and a phone only takes an update that is signed with the same key. `debug.keystore` lies in the repository on purpose: so every APK replaces the one before, no matter who has built it. But everybody who can read the repository can also sign with it, and pass off an app of theirs as an update of this one. That is fine for trying the game on your own phones, and for nothing else.

**A key of your own**, for friends and for the Play Store:

```bash
keytool -genkeypair -v -keystore ~/duskline.jks -alias duskline -keyalg RSA -keysize 4096 -validity 10000
```

Keep the file and its password in two safe places. **Never put them into the repository.** Then, before a build:

```bash
export DUSKLINE_KEYSTORE=~/duskline.jks DUSKLINE_KEYSTORE_PASSWORD='...' DUSKLINE_KEY_ALIAS=duskline
```

`npm run android` and Gradle both take the key from there. An app that was signed with another key, `debug.keystore` for example, has to be removed from a phone first, and what was saved goes with it.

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
