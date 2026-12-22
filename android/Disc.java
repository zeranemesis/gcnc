package org.gcnc;
import android.content.*;
import android.database.*;
import android.net.Uri;
import android.os.*;
import android.os.storage.StorageManager;
import android.provider.OpenableColumns;
import android.system.*;
import java.io.*;
import java.util.UUID;

public final class Disc extends ContentProvider {
 private static final String AUTH="org.gcnc.stream";
 static Uri publish(Context c,Uri src,int id,String ext)throws Exception{
    if(AUTH.equals(src.getAuthority()))throw new IOException();
    String key=UUID.randomUUID().toString();
    SharedPreferences sp=c.getSharedPreferences("discs",0);
    SharedPreferences.Editor ed=sp.edit();
    if(sp.getAll().size()>64)ed.clear();
    ed.putString(key,src.toString()).putInt(key+"-id",id).apply();
    return Uri.parse("content://"+AUTH+"/"+key+"/jeu"+ext);
 }
 private long handle(Uri uri)throws FileNotFoundException{
    if(uri.getPathSegments().size()!=2)throw new FileNotFoundException();
    String key=uri.getPathSegments().get(0);
    SharedPreferences p=getContext().getSharedPreferences("discs",0);
    String src=p.getString(key,null);if(src==null)throw new FileNotFoundException();
    long h;
    try(ParcelFileDescriptor f=getContext().getContentResolver().openFileDescriptor(Uri.parse(src),"r")){
       if(f==null)throw new IOException();
       h=App.open(f.detachFd(),p.getInt(key+"-id",0));
    }catch(Exception e){throw new FileNotFoundException();}
    if(h==0)throw new FileNotFoundException();return h;
 }
 public boolean onCreate(){return true;}
 public ParcelFileDescriptor openFile(Uri uri,String mode)throws FileNotFoundException{
    if(!"r".equals(mode))throw new FileNotFoundException();
    long h=handle(uri);HandlerThread thread=new HandlerThread("GCNC");thread.start();
    try{
        return getContext().getSystemService(StorageManager.class).openProxyFileDescriptor(ParcelFileDescriptor.MODE_READ_ONLY,
        new ProxyFileDescriptorCallback(){
           public long onGetSize(){return App.length(h);}
           public int onRead(long offset,int len,byte[] data)throws ErrnoException{
              int n=App.read(h,offset,len,data);if(n<0)throw new ErrnoException("read",OsConstants.EIO);return n;
           }
           public void onRelease(){App.close(h);thread.quitSafely();}
        },new Handler(thread.getLooper()));
    }catch(Exception e){App.close(h);thread.quitSafely();throw new FileNotFoundException();}
 }
 public Cursor query(Uri u,String[] cols,String sel,String[] args,String sort){
    if(cols==null)cols=new String[]{OpenableColumns.DISPLAY_NAME,OpenableColumns.SIZE};
    MatrixCursor cur=new MatrixCursor(cols);
    try{
        if(u.getPathSegments().size()!=2)return cur;
        String key=u.getPathSegments().get(0);
        SharedPreferences p=getContext().getSharedPreferences("discs",0);
        String src=p.getString(key,null);if(src==null)return cur;
        long size=-1;
        try(ParcelFileDescriptor f=getContext().getContentResolver().openFileDescriptor(Uri.parse(src),"r")){
            if(f!=null)size=App.metaSize(f.detachFd(),p.getInt(key+"-id",0));
        }
        if(size<0)return cur;
        MatrixCursor.RowBuilder row=cur.newRow();
        for(String col:cols){if(OpenableColumns.SIZE.equals(col))row.add(size);
        else if(OpenableColumns.DISPLAY_NAME.equals(col))row.add(u.getLastPathSegment());else row.add(null);}
    }catch(Exception ignored){}
    return cur;
 }
 public String getType(Uri u){return "application/octet-stream";}
 public Uri insert(Uri u,ContentValues v){throw new UnsupportedOperationException();}
 public int update(Uri u,ContentValues v,String s,String[]a){return 0;}
 public int delete(Uri u,String s,String[]a){return 0;}
}
