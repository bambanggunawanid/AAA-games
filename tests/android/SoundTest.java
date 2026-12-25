package id.bambanggunawan.duskline;

import android.media.AudioManager;

/** Runs on a plain JVM, started by java.test.ts, which also writes the few lines that stand in for Android: calls, other music and a game that comes and goes. */
final class SoundTest {
  private static int bad = 0;
  private static void same(String got, String want, String what) { if (!got.equals(want)) { bad++; System.out.println("WRONG " + what + ": \"" + got + "\" instead of \"" + want + "\""); } }
  /** What the page has heard and what Android was asked since the last look. */
  private static String news(MainActivity m) { String s = m.told + "|" + AudioManager.asked; m.told = ""; AudioManager.asked = ""; return s; }

  public static void main(String[] a) {
    MainActivity m = new MainActivity(); Sound s = new Sound(m); s.here(true); s.wanted(false); same(news(m), " 1.0 1.0|", "a silent game takes the speaker from nobody");
    s.wanted(true); same(news(m), " 1.0| +", "music asks for it"); s.wanted(true); same(news(m), " 1.0|", "once");
    s.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK); s.onAudioFocusChange(AudioManager.AUDIOFOCUS_GAIN); same(news(m), " 0.25 1.0|", "quieter while somebody says the way");
    s.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT); s.wanted(true); same(news(m), " 0.0 0.0|", "silent in a call, whatever the page asks for"); s.onAudioFocusChange(AudioManager.AUDIOFOCUS_GAIN); same(news(m), " 1.0|", "and back after it");
    s.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT); news(m); s.here(false); same(news(m), "| -", "given back while nobody looks, and nothing sounds on the way out"); s.onAudioFocusChange(AudioManager.AUDIOFOCUS_GAIN); same(news(m), "|", "late news change nothing"); s.here(true); same(news(m), " 1.0| +", "asked for again on return");
    s.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS); same(news(m), " -1.0|", "the player has started other music"); s.wanted(true); same(news(m), " 1.0| +", "until the ride goes on");
    s.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS); s.wanted(false); same(news(m), " -1.0 1.0|", "or both are heard once the game has no music of its own"); s.here(false); s.here(true); same(news(m), " 1.0|", "and stay so");
    AudioManager.answer = AudioManager.AUDIOFOCUS_REQUEST_DELAYED; s.wanted(true); same(news(m), " 0.0| +", "begun in the middle of a call"); s.onAudioFocusChange(AudioManager.AUDIOFOCUS_GAIN); same(news(m), " 1.0|", "it waits for the end");
    s.wanted(false); same(news(m), " 1.0| -", "sound off"); AudioManager.answer = AudioManager.AUDIOFOCUS_REQUEST_FAILED; s.wanted(true); same(news(m), " 1.0| +", "refused without a reason: a game with sound is better than a silent one"); s.wanted(false); same(news(m), " 1.0|", "and nothing to give back");
    if (bad > 0) System.exit(1); System.out.println("all right");
  }
}
