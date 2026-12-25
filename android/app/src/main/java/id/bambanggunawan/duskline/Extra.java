package id.bambanggunawan.duskline;

import android.webkit.WebView;

/** Something more that the page may talk to, for example rooms on the same Wi-Fi. MainActivity.extras() lists them all. Every call comes on the main thread. */
interface Extra {
  /** A web view that is about to load the game: the place for `web.addJavascriptInterface(...)`. Comes again, with another one, when the page had to be started anew. */
  void attach(WebView web);
  /** The app goes to the background, and comes back. */
  default void onPause() {}
  default void onResume() {}
  /** It ends for good. */
  default void onDestroy() {}
}
