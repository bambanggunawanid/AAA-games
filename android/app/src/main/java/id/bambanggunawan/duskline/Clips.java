package id.bambanggunawan.duskline;

import android.Manifest;
import android.app.Activity;
import android.content.ContentValues;
import android.content.pm.PackageManager;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/** Takes a filmed clip from the page piece by piece and puts it into the gallery, folder Movies/Duskline. Web views have no downloads of their own. */
final class Clips {
  /** For the answer to the question that only Android 8 and 9 ask. */
  static final int ASK = 71;
  interface Say { void done(boolean saved); }

  private final Activity main;
  private OutputStream out;
  /** From Android 10 on: the entry in the gallery, which nobody sees before it is complete. */
  private Uri entry;
  /** Before: a file of our own, moved over at the end. */
  private File file;
  private Say asked;

  Clips(Activity main) { this.main = main; }

  synchronized boolean open(String name, String type) {
    drop();
    if (!name.matches("[A-Za-z0-9][\\w.-]{0,79}") || !type.matches("video/[a-z0-9.+-]{1,40}")) return false;
    try {
      if (Build.VERSION.SDK_INT >= 29) {
        ContentValues v = new ContentValues();
        v.put(MediaStore.MediaColumns.DISPLAY_NAME, name); v.put(MediaStore.MediaColumns.MIME_TYPE, type);
        v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Duskline"); v.put(MediaStore.MediaColumns.IS_PENDING, 1);
        entry = main.getContentResolver().insert(MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY), v);
        out = entry == null ? null : main.getContentResolver().openOutputStream(entry);
      } else out = new FileOutputStream(file = new File(main.getCacheDir(), name));
    } catch (IOException | RuntimeException e) { out = null; }
    if (out == null) drop();
    return out != null;
  }

  /** The next piece. false: something is wrong (a full phone, mostly), and what was there is gone. */
  synchronized boolean part(String base64) {
    if (out == null) return false;
    try { out.write(Base64.decode(base64, Base64.DEFAULT)); return true; } catch (IOException | RuntimeException e) { drop(); return false; }
  }

  synchronized void done(Say say) {
    boolean ok = out != null;
    try { if (ok) out.close(); } catch (IOException e) { ok = false; }
    out = null;
    if (ok && entry != null) {
      ContentValues v = new ContentValues(); v.put(MediaStore.MediaColumns.IS_PENDING, 0);
      ok = main.getContentResolver().update(entry, v, null, null) > 0;
      if (ok) entry = null;
    }
    if (ok && file != null) {
      if (main.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) { asked = say; main.requestPermissions(new String[] { Manifest.permission.WRITE_EXTERNAL_STORAGE }, ASK); return; }
      ok = move();
    }
    drop(); say.done(ok);
  }

  /** The player has answered. */
  synchronized void answered(boolean yes) {
    Say say = asked; if (say == null) return;
    boolean ok = yes && file != null && move();
    drop(); say.done(ok);
  }

  @SuppressWarnings("deprecation")                     // the way of Android 8 and 9
  private boolean move() {
    File to = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES), "Duskline");
    if (!to.isDirectory() && !to.mkdirs()) return false;
    File clip = new File(to, file.getName());
    try (InputStream from = new FileInputStream(file); OutputStream into = new FileOutputStream(clip)) {
      byte[] b = new byte[1 << 16];
      for (int n; (n = from.read(b)) > 0;) into.write(b, 0, n);
    } catch (IOException e) { return false; }
    MediaScannerConnection.scanFile(main, new String[] { clip.getPath() }, null, null);
    return true;
  }

  /** Whatever is unfinished goes away again. */
  synchronized void drop() {
    try { if (out != null) out.close(); } catch (IOException e) { /* it is thrown away anyhow */ }
    if (entry != null) try { main.getContentResolver().delete(entry, null, null); } catch (RuntimeException e) { /* the phone clears old unfinished entries by itself */ }
    if (file != null && !file.delete()) file.deleteOnExit();
    out = null; entry = null; file = null; asked = null;
  }
}
