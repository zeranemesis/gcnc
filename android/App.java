package org.gcnc;
import android.app.*;
import android.content.*;
import android.database.*;
import android.graphics.*;
import android.net.Uri;
import android.os.*;
import android.provider.OpenableColumns;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.util.UUID;
import java.util.concurrent.*;

public final class App extends Activity {
 static {System.loadLibrary("gcnc_core");}
 static native int transform(int src,int dst,int id,int mode);
 static native int transformNamed(int src,int dst,int id,int mode,String name);
 static native String verify(int fd,String expected);
 static native String listJson(int fd);
 static native long metaSize(int fd,int id);
 static native String lastError();
 static native long open(int fd,int id);
 static native long length(long handle);
 static native int read(long handle,long offset,int count,byte[] buffer);
 static native void close(long handle);

 private TextView status,file;
 private EditText game;
 private RadioGroup platform;
 private Uri source;
 private File pending;
 private boolean busy;
 private int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
 private TextView text(LinearLayout column,String label,int size,boolean bold){
    TextView t=new TextView(this); t.setText(label);t.setTextSize(size);t.setTextColor(Color.rgb(25,49,68));
    if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);
    t.setPadding(0,dp(9),0,dp(9));column.addView(t);return t;
 }
 private void button(LinearLayout c,String label,Runnable action){
    Button b=new Button(this);b.setText(label);b.setAllCaps(false);b.setTextSize(16);
    b.setTextColor(Color.WHITE);b.setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.rgb(0,98,96)));
    b.setOnClickListener(v->{if(!busy)action.run();});
    c.addView(b,new LinearLayout.LayoutParams(-1,dp(58)));
 }
 @Override public void onCreate(Bundle bundle){
    super.onCreate(bundle);
    ScrollView scroll=new ScrollView(this);
    LinearLayout c=new LinearLayout(this);c.setOrientation(LinearLayout.VERTICAL);
    scroll.setBackgroundColor(Color.rgb(242,247,247));
    c.setPadding(dp(22),dp(32),dp(22),dp(42));scroll.addView(c);
    text(c,"Native Neuro   /   0.26",16,true);
    text(c,"GameCube et 3DS",28,true);
    text(c,"Choisissez une image ou une archive locale. Les originaux restent en place.",16,false);
    button(c,"Choisir un fichier",()->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"),1));
    file=text(c,"Aucun fichier sélectionné",15,true);
    platform=new RadioGroup(this);platform.setOrientation(LinearLayout.HORIZONTAL);
    for(String name:new String[]{"GameCube","3DS"}){RadioButton r=new RadioButton(this);r.setText(name);r.setId(View.generateViewId());platform.addView(r);}
    platform.check(platform.getChildAt(0).getId());c.addView(platform);
    game=new EditText(this);game.setInputType(2);game.setHint("N° du jeu dans la bibliothèque (0 par défaut)");game.setTextSize(14);c.addView(game);
    button(c,"Compresser",()->convert(1));
    button(c,"Restaurer",()->convert(0));
    button(c,"Protéger une archive",()->convert(2));
    button(c,"Réparer avec un .gcr",()->{if(valid())startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"),3);});
    button(c,"Ouvrir avec un émulateur",this::launch);
    status=text(c,"Pour la lecture directe, choisissez une archive Auto, Compact ou Hybride et une application acceptant les fichiers virtuels.",15,false);
    text(c,"Gardez cette fenêtre ouverte pendant le traitement. Une copie temporaire de la sortie est nécessaire.",13,false);
    setContentView(scroll);
    if(bundle!=null){source=bundle.getParcelable("source");if(source!=null)file.setText(source.getLastPathSegment());}
 }
 @Override protected void onSaveInstanceState(Bundle b){super.onSaveInstanceState(b);b.putParcelable("source",source);}
 private int id(){try{return Integer.parseInt(game.getText().toString());}catch(Exception e){return game.length()==0?0:-1;}}
 private String ext(){return platform.getCheckedRadioButtonId()==platform.getChildAt(0).getId()?".iso":".3ds";}
 private boolean valid(){
    if(source==null||id()<0){status.setText("Sélectionnez un fichier et un numéro valide.");return false;}return true;
 }
 private void launch(){
    if(!valid())return;
    try{
       Uri v=Disc.publish(this,source,id(),ext());
       Intent view=new Intent(Intent.ACTION_VIEW).setDataAndType(v,"application/octet-stream").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
       startActivity(Intent.createChooser(view,"Ouvrir en lecture seule"));
    }catch(Exception e){status.setText("Lecture directe indisponible. Restaurez le fichier avant de le lancer.");}
 }
 private static byte[] digest(InputStream in)throws Exception{
    if(in==null)throw new IOException();
    try(InputStream s=in){
        java.security.MessageDigest h=java.security.MessageDigest.getInstance("SHA-256");
        byte[] buf=new byte[262144];int n;while((n=s.read(buf))!=-1)h.update(buf,0,n);return h.digest();
    }
 }
 private Uri recovery;
 private void convert(int mode){
    if(!valid())return;
    final int number=id();final String suffix=mode==0?ext():mode==2?".gcr":".gcnc";final Uri doc=source;
    busy=true;status.setText("Traitement et vérification en cours…");
    new Thread(()->{
        File tmp=null;
        try{
            tmp=File.createTempFile("gcnc-",".part",getCacheDir());
            try(ParcelFileDescriptor a=getContentResolver().openFileDescriptor(doc,"r");
                ParcelFileDescriptor side=mode==3?getContentResolver().openFileDescriptor(recovery,"r"):null;
                ParcelFileDescriptor b=ParcelFileDescriptor.open(tmp,ParcelFileDescriptor.MODE_READ_WRITE)){
                if(a==null || a.getStatSize()<0 || (mode==3&&side==null) || transform(a.detachFd(),b.detachFd(),mode==3?side.detachFd():number,mode)!=0)
                    throw new IOException("Format, intégrité, espace disponible ou numéro de jeu incorrect.");
            }
            pending=tmp;
            runOnUiThread(()->{
                status.setText("Choisissez où enregistrer le résultat.");
                startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/octet-stream").addCategory(Intent.CATEGORY_OPENABLE)
                  .putExtra(Intent.EXTRA_TITLE,"jeu"+suffix),2);
            });
        }catch(Exception e){
            if(tmp!=null)tmp.delete();runOnUiThread(()->{busy=false;status.setText("Échec. "+e.getMessage());});
        }
    }).start();
 }
 @Override protected void onActivityResult(int request,int result,Intent data){
    super.onActivityResult(request,result,data);
    Uri u=result==RESULT_OK&&data!=null?data.getData():null;
    if(request==3 && u!=null){recovery=u;convert(3);return;}
    if(request==1 && u!=null){
        source=u;
        try{getContentResolver().takePersistableUriPermission(u,Intent.FLAG_GRANT_READ_URI_PERMISSION);}catch(Exception ignored){}
        String name=u.getLastPathSegment();
        try(Cursor c=getContentResolver().query(u,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
            if(c!=null&&c.moveToFirst())name=c.getString(0);
        }catch(Exception ignored){}
        file.setText(name);status.setText("Fichier prêt.");
    }
    if(request!=2 || pending==null)return;
    final File f=pending;pending=null;
    if(u==null||u.equals(source)||u.equals(recovery)){f.delete();busy=false;status.setText("Enregistrement annulé.");return;}
    status.setText("Enregistrement…");
    new Thread(()->{
       boolean success=false;
       try{
         try(InputStream in=new FileInputStream(f);OutputStream out=getContentResolver().openOutputStream(u,"w")){
            if(out==null)throw new IOException();
            byte[] buf=new byte[262144];int n;while((n=in.read(buf))!=-1)out.write(buf,0,n);out.flush();
         }
         if(!java.security.MessageDigest.isEqual(digest(new FileInputStream(f)),digest(getContentResolver().openInputStream(u))))throw new IOException();
         success=true;
       }catch(Exception ignored){}finally{f.delete();}
       final String message=success?"Enregistrement vérifié par SHA-256.":"Copie non vérifiée. Conservez l’original et vérifiez la destination.";
       runOnUiThread(()->{busy=false;status.setText(message);});
    }).start();
 }
}
