package id.bambanggunawan.duskline;

import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioManager;

/** All apps share one speaker. While the game plays its music it asks for the speaker as Android wants it (the "audio focus"): other music stops, and during a phone call nothing of the game is
 *  heard. Where the game's own music is off, other music goes on and the game only adds its noises. The page hears how much it may use, see src/app/host.ts. */
final class Sound implements AudioManager.OnAudioFocusChangeListener {
  /** The speaker is ours; it will come back by itself, after a call for example; it is not ours. */
  private enum Hold { OURS, LENT, GONE }

  private final MainActivity main;
  private final AudioManager speaker;
  private final AudioFocusRequest wish;
  private boolean here, wanted;
  private Hold hold = Hold.GONE;
  /** 1 all of it, 0 nothing, between them while somebody else says a few words, -1: the player has started the music of another app. */
  private float share = 1;

  Sound(MainActivity main) {
    this.main = main; speaker = main.getSystemService(AudioManager.class);
    AudioAttributes what = new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME).setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build();
    // Android can turn some players down by itself, but not every kind that a web view may use: so the page does it
    wish = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN).setAudioAttributes(what).setAcceptsDelayedFocusGain(true).setWillPauseWhenDucked(true).setOnAudioFocusChangeListener(this).build();
  }

  /** Somebody looks at the game, or has gone elsewhere. */
  void here(boolean yes) { here = yes; ask(); }

  /** The page plays music, or no longer. */
  void wanted(boolean yes) { wanted = yes; ask(); }

  private void ask() {
    if (!here || !wanted) {
      if (hold != Hold.GONE) speaker.abandonAudioFocusRequest(wish);
      hold = Hold.GONE; if (here) now(hold, 1);                                // whoever leaves in the middle of a call must not hear the game once more
      return;
    }
    if (hold != Hold.GONE) { now(hold, share); return; }
    int answer = speaker.requestAudioFocus(wish);
    // delayed: a call is going on, and Android will say when it is over. Where the request simply fails, a game with sound is better than a silent one
    if (answer == AudioManager.AUDIOFOCUS_REQUEST_DELAYED) now(Hold.LENT, 0); else now(answer == AudioManager.AUDIOFOCUS_REQUEST_GRANTED ? Hold.OURS : Hold.GONE, 1);
  }

  @Override public void onAudioFocusChange(int change) {
    if (!here || !wanted) return;                                              // news from before it was given back
    if (change == AudioManager.AUDIOFOCUS_GAIN) now(Hold.OURS, 1);
    else if (change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK) now(Hold.LENT, 0.25f);
    else if (change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) now(Hold.LENT, 0);
    else now(Hold.GONE, -1);
  }

  private void now(Hold hold, float share) { this.hold = hold; this.share = share; main.tell("dusklineSound", String.valueOf(share)); }
}
