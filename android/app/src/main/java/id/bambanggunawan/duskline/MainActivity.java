package id.bambanggunawan.duskline;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.GameManager;
import android.app.GameState;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.graphics.Color;
import android.graphics.Insets;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.media.AudioManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.Display;
import android.view.DisplayCutout;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.window.OnBackInvokedDispatcher;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;
import java.util.Map;

/** The whole app: one window with a web view that fills the screen and shows the game out of the APK. The game itself is the same as in a browser; what it asks
 *  of the phone goes through App.java. */
public final class MainActivity extends Activity {
  /** The oldest web view that shows the interface as it is meant (Chromium 111, spring 2023). It is updated by the store, on every Android from 8 on. */
  private static final int OLDEST = 111;
  private static final int NIGHT = 0xff15121a;

  private FrameLayout frame;
  /** null while there are only words on the screen, see notice(). */
  private WebView web;
  private View emblem;
  private App app;
  Sound sound;
  private Extra[] extras = {};
  /** Read by App on its own thread. */
  volatile String edges = "0,0,0,0";
  private boolean here, riding;
  /** The game has to be started again as soon as somebody looks. */
  private boolean again;
  private int falls; private long fellAt;
  /** Kept between two runs: "here" while somebody looks at the game, "falls", and "with" which web view and which version of the app they happened. See stumbles(). */
  private SharedPreferences notes;
  private boolean fell;

  /** The place for further bridges between page and phone. */
  private Extra[] extras() { return new Extra[] { /* new Nearby(this) */ }; }

  @SuppressWarnings("deprecation")                     // on Android 11 to 14 the window still has to be told to go under the bars
  @Override protected void onCreate(Bundle saved) {
    super.onCreate(saved);
    setVolumeControlStream(AudioManager.STREAM_MUSIC);
    Window w = getWindow(); WindowManager.LayoutParams p = w.getAttributes();
    // the picture also goes under the camera, the interface keeps clear of it
    if (Build.VERSION.SDK_INT >= 28) p.layoutInDisplayCutoutMode = Build.VERSION.SDK_INT >= 30 ? WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS : WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
    w.setAttributes(p); if (Build.VERSION.SDK_INT >= 30) w.setDecorFitsSystemWindows(false);
    if ((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0) WebView.setWebContentsDebuggingEnabled(true);
    setContentView(frame = new FrameLayout(this)); immersive();
    if (Build.VERSION.SDK_INT < 30) w.getDecorView().setOnSystemUiVisibilityChangeListener(seen -> { if ((seen & View.SYSTEM_UI_FLAG_FULLSCREEN) == 0) immersive(); });
    if (Build.VERSION.SDK_INT >= 33) getOnBackInvokedDispatcher().registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, this::back);
    notes = getSharedPreferences("start", MODE_PRIVATE); fell = notes.getBoolean("here", false);
    app = new App(this); sound = new Sound(this); extras = extras(); open(false);
  }

  /* ---------- the web view ---------- */

  /** Starts the game. `light` asks for the lightest picture. */
  @SuppressLint("SetJavaScriptEnabled")                // the game is a program
  private void open(boolean light) {
    again = false; frame.removeAllViews(); int engine = 0;
    // the store may be exchanging the web view in this very moment, or somebody has switched it off
    try { engine = Site.engine(WebSettings.getDefaultUserAgent(this)); web = new WebView(this); } catch (RuntimeException e) { web = null; }
    if (web == null || (engine > 0 && engine < OLDEST)) { close(); notice(R.string.old, R.string.old_text, R.string.old_go, app::store); again = true; return; }

    WebSettings s = web.getSettings();
    s.setJavaScriptEnabled(true); s.setDomStorageEnabled(true); s.setMediaPlaybackRequiresUserGesture(false);
    s.setAllowFileAccess(false); s.setAllowContentAccess(false); s.setGeolocationEnabled(false); s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
    s.setSupportZoom(false); s.setBuiltInZoomControls(false); s.setTextZoom(100);      // letters are measured for this picture
    web.setBackgroundColor(NIGHT); web.setOverScrollMode(View.OVER_SCROLL_NEVER); web.setVerticalScrollBarEnabled(false); web.setHorizontalScrollBarEnabled(false);
    web.setDefaultFocusHighlightEnabled(false); web.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS); web.setHapticFeedbackEnabled(false);
    web.setRendererPriorityPolicy(WebView.RENDERER_PRIORITY_IMPORTANT, false);
    // a long press belongs to the thumbs; only where one writes it still offers to paste
    web.setOnLongClickListener(v -> web == null || web.getHitTestResult().getType() != WebView.HitTestResult.EDIT_TEXT_TYPE);
    web.setOnApplyWindowInsetsListener((v, in) -> { measure(in); return v.onApplyWindowInsets(in); });
    web.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> hold());
    web.setWebViewClient(new Pages());
    web.addJavascriptInterface(app, "DusklineApp"); for (Extra x : extras) x.attach(web);

    ViewGroup.LayoutParams all = new ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);
    frame.addView(web, all); emblem = new View(this); emblem.setBackgroundResource(R.drawable.splash); frame.addView(emblem, all); emblem.postDelayed(this::shown, 8000);
    web.requestFocus(); boolean now = fell; int n = stumbles(engine); web.loadUrl(Site.HOME + Site.ask(n, light || (now && n > 1)));
  }

  /** A web view draws inside the app itself. When a graphics driver stumbles, and WebGPU is new to all of them on phones, the whole app is gone, and would be again at every start. So there is
   *  a note for as long as somebody looks. Whoever finds one at the start has fallen: this phone then draws with WebGL, until the web view or the app is a newer one. */
  private int stumbles(int engine) {
    String with = engine + " " + app.version(); int n = with.equals(notes.getString("with", "")) ? notes.getInt("falls", 0) + (fell ? 1 : 0) : 0; fell = false;
    notes.edit().putString("with", with).putInt("falls", n).apply(); return n;
  }
  private void look(boolean yes) { here = yes; notes.edit().putBoolean("here", yes).apply(); }

  private void close() {
    if (web == null) return;
    WebView old = web; web = null; frame.removeView(old); old.destroy();
    screen(""); sound.wanted(false);                   // nobody rides any more: the display may go dark again, and the speaker is free
  }

  /** The emblem in front of the page makes room. From then on the page covers everything, and the splash behind it need not be painted in every frame any more. */
  void shown() { View e = emblem; emblem = null; if (e != null) e.animate().alpha(0).setDuration(260).withEndAction(() -> { frame.removeView(e); getWindow().setBackgroundDrawable(null); }); }

  /** Calls a function of the page, if it is there. `what` is written by this app alone. */
  void tell(String name, String what) { if (web != null) web.evaluateJavascript("window." + name + "&&" + name + "(" + what + ")", null); }

  private final class Pages extends WebViewClient {
    private final Map<String, String> head = Collections.singletonMap("Cache-Control", "no-cache");
    /** Hands out the game. Called beside the main thread, for several files at a time; the web view reads the stream piece by piece. */
    @Override public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest ask) {
      String url = ask.getUrl().toString();
      if (!Site.ours(url)) return null;
      String file = "GET".equals(ask.getMethod()) ? Site.file(url) : null;
      if (file != null) try { String type = Site.type(file); return new WebResourceResponse(type, Site.letters(type), 200, "OK", head, getAssets().open(file, AssetManager.ACCESS_STREAMING)); } catch (IOException e) { /* there is no such file */ }
      return new WebResourceResponse("text/plain", "utf-8", 404, "Not Found", head, new ByteArrayInputStream("Not found.\n".getBytes(StandardCharsets.UTF_8)));
    }
    /** No other page ever loads in here. */
    @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest ask) {
      Uri to = ask.getUrl();
      if (Site.ours(to.toString())) return false;
      if ("https".equals(to.getScheme()) || "http".equals(to.getScheme())) app.start(new Intent(Intent.ACTION_VIEW, to).addCategory(Intent.CATEGORY_BROWSABLE));
      return true;
    }
    /** The page's own process has ended, nearly always because the phone ran out of memory. Without this the whole app would end with it. */
    @Override public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail why) {
      if (view != web) return true;
      long now = SystemClock.elapsedRealtime(); falls = now - fellAt < 120_000 ? falls + 1 : 1; fellAt = now; close();
      if (!here) again = true;                                                       // the phone needed the room for somebody else: that says nothing about the picture
      else if (falls < 3) frame.post(() -> open(true)); else notice(R.string.full, R.string.full_text, R.string.full_go, () -> { falls = 0; open(true); });
      return true;
    }
  }

  /* ---------- the window ---------- */

  /** Picture to every edge. A swipe brings the bars back for a moment. */
  @SuppressWarnings("deprecation")                     // the way before Android 11
  private void immersive() {
    if (Build.VERSION.SDK_INT >= 30) {
      WindowInsetsController c = getWindow().getInsetsController();
      if (c != null) { c.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE); c.hide(WindowInsets.Type.systemBars()); }
    } else getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
  }

  /** What the camera cutout takes from the edges, and the bars where they stay (windows on a desktop). New web views tell the page themselves, older ones do not. */
  private void measure(WindowInsets in) {
    // the keyboard has brought the bars along and is gone again
    if (Build.VERSION.SDK_INT >= 30 && !in.isVisible(WindowInsets.Type.ime()) && in.isVisible(WindowInsets.Type.navigationBars())) frame.post(this::immersive);
    int l = 0, t = 0, r = 0, b = 0;
    if (Build.VERSION.SDK_INT >= 30) { Insets i = in.getInsets(WindowInsets.Type.displayCutout() | WindowInsets.Type.systemBars()); l = i.left; t = i.top; r = i.right; b = i.bottom; }
    else if (Build.VERSION.SDK_INT >= 28 && in.getDisplayCutout() != null) { DisplayCutout c = in.getDisplayCutout(); l = c.getSafeInsetLeft(); t = c.getSafeInsetTop(); r = c.getSafeInsetRight(); b = c.getSafeInsetBottom(); }
    float d = getResources().getDisplayMetrics().density; String now = String.format(Locale.ROOT, "%.1f,%.1f,%.1f,%.1f", l / d, t / d, r / d, b / d);
    if (!now.equals(edges)) { edges = now; tell("dusklineEdges", "'" + now + "'"); }
  }

  void screen(String name) {
    boolean ride = name.equals("ride"), loading = name.equals("loading");
    if (ride || loading || name.equals("lobby")) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    if (Build.VERSION.SDK_INT >= 33) { GameManager g = getSystemService(GameManager.class); if (g != null) g.setGameState(new GameState(loading, ride ? GameState.MODE_GAMEPLAY_UNINTERRUPTIBLE : GameState.MODE_CONTENT)); }      // phones hurry while a game loads
    riding = ride; hold();
  }

  /** While somebody rides, a thumb that comes in from the side steers and does not mean "back". */
  private void hold() {
    if (web == null || Build.VERSION.SDK_INT < 29) return;
    int w = web.getWidth(), h = web.getHeight(), edge = Math.round(48 * getResources().getDisplayMetrics().density);
    web.setSystemGestureExclusionRects(riding ? Arrays.asList(new Rect(0, 0, edge, h), new Rect(w - edge, 0, w, h)) : Collections.emptyList());
  }

  /** Lets the screen refresh as often as the player aims for, at the resolution it has. Everything below 60 would make the menus sluggish. */
  @SuppressWarnings("deprecation")                     // the display before Android 11
  void frames(int aim) {
    Display d = Build.VERSION.SDK_INT >= 30 ? getDisplay() : getWindowManager().getDefaultDisplay(); if (d == null) return;
    Display.Mode now = d.getMode(); Display.Mode[] same = Arrays.stream(d.getSupportedModes()).filter(m -> m.getPhysicalWidth() == now.getPhysicalWidth() && m.getPhysicalHeight() == now.getPhysicalHeight()).toArray(Display.Mode[]::new);
    float[] rates = new float[same.length]; for (int i = 0; i < same.length; i++) rates[i] = same[i].getRefreshRate();
    int best = Site.rate(rates, Math.max(60, aim)); if (best < 0) return;
    WindowManager.LayoutParams p = getWindow().getAttributes(); if (p.preferredDisplayModeId != same[best].getModeId()) { p.preferredDisplayModeId = same[best].getModeId(); getWindow().setAttributes(p); }
    if (Build.VERSION.SDK_INT >= 35 && web != null) web.setRequestedFrameRate(rates[best]);
  }

  /* ---------- coming and going ---------- */

  /** Back is Escape in the game: it pauses the ride and leaves menus. Where the game has nothing to go back to, the app makes room for whatever was there before. */
  private void back() {
    if (web == null) { moveTaskToBack(true); return; }
    web.evaluateJavascript("!!window.dusklineBack&&dusklineBack()", used -> { if (!"true".equals(used)) moveTaskToBack(true); });
  }
  @SuppressWarnings("deprecation") @SuppressLint("GestureBackNavigation")          // up to Android 12
  @Override public void onBackPressed() { back(); }

  /** The page hears that nobody looks (visibilitychange): a ride alone waits, the sound goes. */
  @Override protected void onPause() { look(false); sound.here(false); if (web != null) web.onPause(); for (Extra x : extras) x.onPause(); super.onPause(); }
  @Override protected void onResume() {
    super.onResume(); look(true); immersive(); if (web != null) web.onResume(); sound.here(true); for (Extra x : extras) x.onResume();
    if (web == null && again) open(false);
  }
  @Override protected void onDestroy() { for (Extra x : extras) x.onDestroy(); app.clips.drop(); close(); super.onDestroy(); }
  @Override public void onWindowFocusChanged(boolean has) { super.onWindowFocusChanged(has); if (has) immersive(); }
  @Override public void onRequestPermissionsResult(int code, String[] what, int[] answers) {
    super.onRequestPermissionsResult(code, what, answers);
    if (code == Clips.ASK) app.clips.answered(answers.length > 0 && answers[0] == PackageManager.PERMISSION_GRANTED);
  }

  /** Words in place of the game, with one thing to press. */
  private void notice(int title, int text, int button, Runnable go) {
    float d = getResources().getDisplayMetrics().density; int gap = Math.round(14 * d);
    LinearLayout box = new LinearLayout(this); box.setOrientation(LinearLayout.VERTICAL); box.setGravity(Gravity.CENTER); box.setBackgroundColor(NIGHT); box.setPadding(4 * gap, gap, 4 * gap, gap);
    ImageView sun = new ImageView(this); sun.setImageResource(R.drawable.emblem); box.addView(sun, Math.round(76 * d), Math.round(76 * d));
    TextView head = new TextView(this), body = new TextView(this); Button press = new Button(this);
    head.setText(title); head.setTextSize(24); head.setTypeface(Typeface.SERIF); head.setTextColor(Color.WHITE); head.setGravity(Gravity.CENTER); head.setPadding(0, gap, 0, gap / 2); box.addView(head);
    body.setText(text); body.setTextSize(16); body.setTextColor(0xffe8e0e6); body.setGravity(Gravity.CENTER); body.setMaxWidth(Math.round(520 * d)); body.setPadding(0, 0, 0, gap); box.addView(body);
    press.setText(button); press.setAllCaps(false); press.setTextSize(16); press.setOnClickListener(v -> go.run()); box.addView(press, ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    frame.removeAllViews(); frame.addView(box, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)); press.requestFocus();
  }
}
