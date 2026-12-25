package id.bambanggunawan.duskline;

import android.annotation.SuppressLint;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.media.AudioAttributes;
import android.net.Uri;
import android.os.Build;
import android.os.VibrationAttributes;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.os.VibratorManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;

/** What the page may ask of the phone: `DusklineApp` in JavaScript, see src/app/host.ts. Only the game's own pages are ever loaded, so nobody else can call this.
 *  Calls come on a thread beside the main one. The answers that take time go back through functions of the page, see MainActivity.tell(). */
final class App {
  private final MainActivity main;
  private final Vibrator motor;
  final Clips clips;

  App(MainActivity main) { this.main = main; motor = motor(main); clips = new Clips(main); }

  @SuppressWarnings("deprecation")                     // the way before Android 12
  private static Vibrator motor(Context c) {
    if (Build.VERSION.SDK_INT >= 31) return c.getSystemService(VibratorManager.class).getDefaultVibrator();
    return (Vibrator) c.getSystemService(Context.VIBRATOR_SERVICE);
  }

  /** "0.1.0 (12345)", for reports of what does not work. */
  @JavascriptInterface public String version() {
    try { PackageInfo p = main.getPackageManager().getPackageInfo(main.getPackageName(), 0); return p.versionName + " (" + (Build.VERSION.SDK_INT >= 28 ? p.getLongVersionCode() : old(p)) + ")"; } catch (PackageManager.NameNotFoundException e) { return ""; }
  }
  @SuppressWarnings("deprecation") private static long old(PackageInfo p) { return p.versionCode; }

  /** The first picture of the page is there, the emblem in front of it may go. */
  @JavascriptInterface public void ready() { main.runOnUiThread(main::shown); }

  /** What cutout and bars take from the edges, "left,top,right,bottom" in the page's own pixels. Changes come by themselves. */
  @JavascriptInterface public String edges() { return main.edges; }

  /** Which screen the player looks at: "loading", "title", "lobby", "ride", "paused" and so on. While riding or waiting for friends the phone stays awake. */
  @JavascriptInterface public void screen(String name) { main.runOnUiThread(() -> main.screen(String.valueOf(name))); }

  /** The page plays music, or it has fallen silent. The answer goes to `dusklineSound(how much of the speaker it may use)`. */
  @JavascriptInterface public void sound(boolean on) { main.runOnUiThread(() -> main.sound.wanted(on)); }

  /** Frames a second that the player aims for. */
  @JavascriptInterface public void frames(int aim) { main.runOnUiThread(() -> main.frames(Math.max(30, Math.min(240, aim)))); }

  /** A knock in the hand: how long in ms, how strong from 1 to 255. */
  @SuppressLint("MissingPermission")                   // VIBRATE is in the manifest
  @SuppressWarnings("deprecation")                     // the way before Android 13
  @JavascriptInterface public void buzz(int ms, int strength) {
    if (motor == null || !motor.hasVibrator()) return;
    int s = Math.max(1, Math.min(255, strength)), t = Math.max(1, Math.min(800, ms));
    // motors that only know on and off run shorter for a light knock
    VibrationEffect knock = motor.hasAmplitudeControl() ? VibrationEffect.createOneShot(t, s) : VibrationEffect.createOneShot(Math.max(12, t * s / 255), VibrationEffect.DEFAULT_AMPLITUDE);
    if (Build.VERSION.SDK_INT >= 33) motor.vibrate(knock, VibrationAttributes.createForUsage(VibrationAttributes.USAGE_MEDIA)); else motor.vibrate(knock, new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME).build());
  }

  /** Android's own share sheet. */
  @JavascriptInterface public void share(String text) {
    if (text == null || text.isEmpty() || text.length() > 2000) return;
    start(Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text), null));
  }

  /** The store page of the web view that draws the game on this phone. */
  @JavascriptInterface public void store() {
    PackageInfo p = WebView.getCurrentWebViewPackage(); String id = p == null || p.packageName.equals("com.android.webview") ? "com.google.android.webview" : p.packageName;
    if (!start(new Intent(Intent.ACTION_VIEW, Uri.parse("market://details?id=" + id)))) start(new Intent(Intent.ACTION_VIEW, Uri.parse("https://play.google.com/store/apps/details?id=" + id)));
  }
  boolean start(Intent i) { try { main.startActivity(i); return true; } catch (ActivityNotFoundException | SecurityException e) { return false; } }

  /* a clip for the gallery, in pieces */
  @JavascriptInterface public boolean clipOpen(String name, String type) { return name != null && type != null && clips.open(name, type); }
  @JavascriptInterface public boolean clipPart(String base64) { return base64 != null && clips.part(base64); }
  /** The answer goes to `dusklineClip(true or false)`: Android 8 and 9 first ask the player. */
  @JavascriptInterface public void clipDone() { main.runOnUiThread(() -> clips.done(saved -> main.tell("dusklineClip", saved ? "true" : "false"))); }
}
