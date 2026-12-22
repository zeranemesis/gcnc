package org.gcnc;
import android.app.Instrumentation;
import android.os.*;
import android.content.Context;
import android.net.Uri;
import java.io.*;
import java.util.Arrays;

public final class Check extends Instrumentation{
 public void onCreate(Bundle b){super.onCreate(b);start();}
 static int from(File file)throws Exception{return ParcelFileDescriptor.open(file,ParcelFileDescriptor.MODE_READ_ONLY).detachFd();}
 static int to(File file)throws Exception{return ParcelFileDescriptor.open(file,ParcelFileDescriptor.MODE_CREATE|ParcelFileDescriptor.MODE_TRUNCATE|ParcelFileDescriptor.MODE_READ_WRITE).detachFd();}
 public void onStart(){
    Bundle result=new Bundle();
    try{
       Context c=getTargetContext();
       File packed=new File(c.getFilesDir(),"windows.gcnc"),raw=new File(c.getFilesDir(),"restored.bin"),back=new File(c.getFilesDir(),"android.gcnc");
       if(App.transform(from(packed),to(raw),0,0)!=0)throw new IOException("unpack: "+App.lastError());
       if(App.transformNamed(from(raw),to(back),0,1,"image")!=0)throw new IOException("pack: "+App.lastError());
       String vhash=App.verify(from(back),null);
       if(vhash==null||vhash.length()!=64)throw new IOException("verify: "+App.lastError());
       String listed=App.listJson(from(back));
       if(listed==null||!listed.contains("\"name\":\"image\""))throw new IOException("listJson: "+listed);
       long metaSz=App.metaSize(from(back),0);
       if(metaSz!=raw.length())throw new IOException("metaSize mismatch: "+metaSz);
       File side=new File(c.getFilesDir(),"android.gcr"),fixed=new File(c.getFilesDir(),"fixed.gcnc");
       if(App.transform(from(packed),to(side),0,2)!=0)throw new IOException("protect: "+App.lastError());
       try(RandomAccessFile bad=new RandomAccessFile(packed,"rw")){
           bad.writeByte(0);bad.setLength(bad.length()-1);
       }
       if(App.transform(from(packed),to(fixed),from(new File(c.getFilesDir(),"windows.gcr")),3)!=0)throw new IOException("repair: "+App.lastError());
       packed=fixed;
       Uri virtual=Disc.publish(c,Uri.fromFile(packed),0,".3ds");
       try(ParcelFileDescriptor file=c.getContentResolver().openFileDescriptor(virtual,"r");
           FileInputStream stream=new FileInputStream(file.getFileDescriptor());
           RandomAccessFile orig=new RandomAccessFile(raw,"r")){
          if(file.getStatSize()!=raw.length())throw new IOException("length");
          DataInputStream reader=new DataInputStream(stream);
          byte[] a=new byte[65536],b=new byte[65536];
          for(int i=0;i<32;i++){
              long off=i<16?i*65536:(raw.length()-65536)*(i-16)/15;
              orig.seek(off);orig.readFully(a);stream.getChannel().position(off);reader.readFully(b);
              if(!Arrays.equals(a,b))throw new IOException("range "+i);
          }
       }
       result.putString("result","OK size "+raw.length()+" proxy ranges 32");finish(-1,result);
    }catch(Throwable e){result.putString("result",android.util.Log.getStackTraceString(e));finish(0,result);}
 }
}
