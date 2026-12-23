using System;
using System.IO;
using System.Linq;
using System.Drawing;
using System.Text;
using System.Diagnostics;
using System.Windows.Forms;
using System.Threading.Tasks;
using System.Security.Cryptography;
using System.Globalization;
using System.Text.RegularExpressions;

class GCNC : Form {
 static string Engine(){
    string dir=AppDomain.CurrentDomain.BaseDirectory;
    string arch=Environment.GetEnvironmentVariable("PROCESSOR_ARCHITEW6432")??Environment.GetEnvironmentVariable("PROCESSOR_ARCHITECTURE");
    string sub=arch=="ARM64"?"arm64":Environment.Is64BitOperatingSystem?"x64":"x86";
    string path=Path.Combine(dir,sub,"native-neuro.exe");return File.Exists(path)?path:Path.Combine(dir,"native-neuro.exe");
 }
 readonly string cli=Engine();
 readonly string cache=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"GCNC","Active");
 readonly TextBox path=new TextBox(), log=new TextBox();
 readonly ComboBox mode=new ComboBox(),console=new ComboBox();
 readonly NumericUpDown number=new NumericUpDown();
 readonly FlowLayoutPanel bar=new FlowLayoutPanel();
 readonly Label state=new Label();
 bool busy;
 static string Q(string s){if(s.Contains("\""))throw new Exception("Nom invalide.");return "\""+s+"\"";}
 static string Hash(string s){
   using(var f=File.OpenRead(s))using(var h=SHA256.Create())return BitConverter.ToString(h.ComputeHash(f)).Replace("-","").ToLowerInvariant();
 }
 string Run(string args){
   var info=new ProcessStartInfo(cli,args){UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true,StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8};
   using(var p=Process.Start(info)){
     var err=p.StandardError.ReadToEndAsync();string r=p.StandardOutput.ReadToEnd();p.WaitForExit();
     if(p.ExitCode!=0)throw new IOException(err.Result.Trim()+"\r\n"+r);
     return r;
   }
 }
 static string Reference(string src) {
    if(!File.Exists(src+".sha256"))return "";
    string hash=File.ReadAllText(src+".sha256").Trim();
    if(!Regex.IsMatch(hash,"^[0-9A-Fa-f]{64}$"))throw new IOException("Référence SHA-256 incorrecte.");
    return hash.ToLowerInvariant();
 }
 static void CheckReference(string src){
    var expected=Reference(src);
    if(expected!="" && Hash(src)!=expected)throw new IOException("L’empreinte de l’archive diffère de la référence.");
 }
 static void WriteReference(string archive,string log){
    var m=Regex.Match(log,"archive SHA256 ([0-9a-f]{64})");
    if(!m.Success||Hash(archive)!=m.Groups[1].Value)throw new IOException("Contrôle du fichier final impossible.");
    using(var f=new FileStream(archive+".sha256",FileMode.CreateNew,FileAccess.Write))
    using(var w=new StreamWriter(f,Encoding.ASCII))w.WriteLine(m.Groups[1].Value);
 }
 async void Work(Func<string> job){
    if(busy)return;busy=true;bar.Enabled=false;state.Text="Traitement et vérification en cours…";
    try{log.Text=await Task.Run(job);state.Text="Terminé";}
    catch(Exception e){log.Text=e.Message;state.Text="Échec • conservez votre original";}
    finally{busy=false;bar.Enabled=true;}
 }
 void ButtonFor(string caption,Action action){
    var b=new Button{Text=caption,AutoSize=true,Height=39,BackColor=Color.FromArgb(8,93,92),ForeColor=Color.White,FlatStyle=FlatStyle.Flat,Padding=new Padding(8,5,8,5)};
    b.Click+=(s,e)=>{try{action();}catch(Exception ex){log.Text=ex.Message;}};bar.Controls.Add(b);
 }
 string Existing(){if(!File.Exists(path.Text))throw new IOException("Choisissez un fichier existant.");return path.Text;}
 string Destination(string suggested){
    using(var d=new SaveFileDialog{FileName=suggested,OverwritePrompt=true}){
      if(d.ShowDialog()!=DialogResult.OK)return null;
      if(File.Exists(d.FileName))throw new IOException("Choisissez un nouveau nom, aucun fichier ne sera remplacé.");
      return d.FileName;
    }
 }
 void Pack(bool library){
    string[] files;
    if(library){using(var d=new OpenFileDialog{Multiselect=true,Title="Choisissez les images à regrouper"}){if(d.ShowDialog()!=DialogResult.OK)return;files=d.FileNames;}}
    else files=new[]{Existing()};
    var dst=Destination(library?"collection.gcnc":Path.GetFileName(files[0])+".gcnc");if(dst==null)return;
    var method=new[]{"ncm","auto","compact","play","compress","hybrid"}[mode.SelectedIndex];
    if(File.Exists(dst+".sha256"))throw new IOException("Une référence SHA-256 existe déjà.");
    var threads=Math.Min(16,Environment.ProcessorCount);
    var cmd=method=="ncm"?"ncm "+Q(dst)+" "+threads+" "+String.Join(" ",files.Select(Q)):library?"library "+Q(dst)+" "+threads+" "+String.Join(" ",files.Select(Q)):method+" "+Q(files[0])+" "+Q(dst);
    Work(()=>{var r=Run(cmd);WriteReference(dst,r);return r+"\r\nTransférez aussi le fichier .sha256 et gardez une copie de confiance.";});
 }
 string Extract(string src,string dst,int id){
    CheckReference(src);
    string magic;using(var f=File.OpenRead(src)){var b=new byte[4];f.Read(b,0,4);magic=Encoding.ASCII.GetString(b);}
    if(magic.StartsWith("GCA")||magic.StartsWith("GC1"))return Run("extract "+Q(src)+" "+Q(dst)+" "+id);
    if(id!=0)throw new IOException("Archive individuelle. Utilisez le numéro 0.");
    return Run("decompress "+Q(src)+" "+Q(dst));
 }
 // Only expire generated cache images with intact digests, never user inputs.
 void Expire(){
    Directory.CreateDirectory(cache);
    foreach(var meta in Directory.GetFiles(cache,"*.usage")){
      try{
        string key=Path.GetFileNameWithoutExtension(meta);
        if(!Regex.IsMatch(key,"^[0-9a-f]{64}-[0-9]+\\.(iso|3ds)$"))continue;
        if(File.GetLastWriteTimeUtc(meta)>DateTime.UtcNow.AddDays(-14))continue;
        string image=Path.Combine(cache,key);
        if(File.Exists(image)&&Hash(image)==File.ReadAllText(meta).Trim())File.Delete(image);
        if(!File.Exists(image))File.Delete(meta);
      }catch(IOException){}catch(UnauthorizedAccessException){}
    }
 }
 void Launch(){
    var src=Existing();int id=(int)number.Value;bool gc=console.SelectedIndex==0;
    string emulator=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),"Dolphin","Dolphin.exe");
    if(!gc||!File.Exists(emulator)){
      using(var pick=new OpenFileDialog{Title=gc?"Choisissez Dolphin.exe":"Choisissez votre émulateur 3DS",Filter="Application|*.exe"}){
        if(pick.ShowDialog()!=DialogResult.OK)return;emulator=pick.FileName;
      }
    }
    Work(()=>{
       Expire();CheckReference(src);string digest=Hash(src);
       string img=Path.Combine(cache,digest+"-"+id+(gc?".iso":".3ds"));
       bool hit=File.Exists(img);
       if(!hit){
         var report=Extract(src,img,id);
         var h=Regex.Match(report,"output SHA256 ([0-9a-f]{64})");
         if(!h.Success||Hash(img)!=h.Groups[1].Value)throw new IOException("Vérification de la copie impossible.");
         using(var f=new FileStream(img+".usage",FileMode.CreateNew,FileAccess.Write))
         using(var w=new StreamWriter(f))w.Write(h.Groups[1].Value);
       }else if(!File.Exists(img+".usage")||Hash(img)!=File.ReadAllText(img+".usage").Trim())throw new IOException("Cache modifié. Vérifiez le dossier "+cache);
       File.SetLastWriteTimeUtc(img+".usage",DateTime.UtcNow);
       Process.Start(new ProcessStartInfo(emulator,(gc?"-e ":"")+Q(img)){UseShellExecute=false});
       return (hit?"Copie active vérifiée":"Jeu restauré et vérifié")+"\r\n"+img+"\r\nCache renouvelé pour 14 jours.";
    });
 }
 public GCNC(){
    Text="Native Neuro 0.26   •   Compression 100% Neuronale";Font=new Font("Segoe UI",10);MinimumSize=new Size(780,530);Size=new Size(930,595);StartPosition=FormStartPosition.CenterScreen;
    BackColor=Color.FromArgb(241,246,247);ForeColor=Color.FromArgb(22,51,70);
    var root=new TableLayoutPanel{Dock=DockStyle.Fill,Padding=new Padding(22),ColumnCount=1,RowCount=7};Controls.Add(root);
    foreach(float h in new float[]{52,44,52,152,34})root.RowStyles.Add(new RowStyle(SizeType.Absolute,h));
    root.RowStyles.Add(new RowStyle(SizeType.Percent,100));root.RowStyles.Add(new RowStyle(SizeType.Absolute,48));
    root.Controls.Add(new Label{Text="Native Neuro    /    Bibliothèque de jeux",AutoSize=true,Font=new Font("Segoe UI",18,FontStyle.Bold)});
    path.Dock=DockStyle.Fill;path.AllowDrop=true;path.DragEnter+=(s,e)=>{if(e.Data.GetDataPresent(DataFormats.FileDrop))e.Effect=DragDropEffects.Copy;};
    path.DragDrop+=(s,e)=>path.Text=((string[])e.Data.GetData(DataFormats.FileDrop))[0];root.Controls.Add(path);
    var opts=new FlowLayoutPanel{Dock=DockStyle.Fill};root.Controls.Add(opts);
    mode.DropDownStyle=console.DropDownStyle=ComboBoxStyle.DropDownList;mode.Width=220;mode.Items.AddRange(new[]{"Neuronal 100% • auto","Auto • vérifié","Compact • RAM limitée","Play • rapide","Dense • archivage","Hybride 0.10"});mode.SelectedIndex=0;
    console.Items.AddRange(new[]{"GameCube","3DS"});console.SelectedIndex=0;
    number.Maximum=1000000;number.Width=86;
    opts.Controls.AddRange(new Control[]{mode,console,new Label{Text="N° du jeu",AutoSize=true,Padding=new Padding(9,5,0,0)},number});
    root.Controls.Add(bar);bar.Dock=DockStyle.Fill;
    ButtonFor("Choisir",()=>{using(var d=new OpenFileDialog()){if(d.ShowDialog()==DialogResult.OK){path.Text=d.FileName;console.SelectedIndex=d.FileName.ToLowerInvariant().Contains(".3ds")?1:0;}}});
    ButtonFor("Compresser",()=>Pack(false));ButtonFor("Regrouper",()=>Pack(true));
    ButtonFor("Lister",()=>{var s=Existing();Work(()=>Run("list "+Q(s)));});
    ButtonFor("Vérifier",()=>{var s=Existing();Work(()=>Run("verify "+Q(s)+" "+Reference(s)));});
    ButtonFor("Restaurer",()=>{var s=Existing();var d=Destination(console.SelectedIndex==0?"jeu.iso":"jeu.3ds");int id=(int)number.Value;if(d!=null)Work(()=>Extract(s,d,id));});
    ButtonFor("Lancer",Launch);
    ButtonFor("Protéger",()=>{
      var s=Existing();var d=Destination(Path.GetFileName(s)+".gcr");
      if(d!=null)Work(()=>{CheckReference(s);return Run("protect "+Q(s)+" "+Q(d))+"\r\nProtection créée. Conservez le .gcr séparément.";});
    });
    ButtonFor("Réparer",()=>{
      var s=Existing();
      using(var pick=new OpenFileDialog{Filter="Protection GCNC|*.gcr|Tous|*.*"}){
        if(pick.ShowDialog()!=DialogResult.OK)return;
        var side=pick.FileName;var d=Destination("repare.gcnc");
        if(d!=null)Work(()=>{var r=Run("repair "+Q(s)+" "+Q(side)+" "+Q(d));WriteReference(d,r);return r;});
      }
    });
    state.Text="Choisissez ou déposez un fichier dans le champ ci-dessus.";state.Dock=DockStyle.Fill;root.Controls.Add(state);
    log.Multiline=true;log.ReadOnly=true;log.ScrollBars=ScrollBars.Vertical;log.Dock=DockStyle.Fill;log.BackColor=Color.White;
    log.Text="Vérifier décode toute l’archive sans créer une seconde image.\r\nLancer conserve une copie locale du jeu pendant 14 jours après sa dernière utilisation.";
    root.Controls.Add(log);root.Controls.Add(new Label{Text="Les originaux restent en place. Conservez une sauvegarde indépendante de vos jeux.",Dock=DockStyle.Fill,TextAlign=ContentAlignment.MiddleLeft});
    FormClosing+=(s,e)=>{if(busy){e.Cancel=true;state.Text="Attendez la fin de la vérification avant de fermer.";}};Shown+=(s,e)=>Task.Run(()=>Expire());
 }
 [STAThread] static void Main(string[] args){Application.EnableVisualStyles();using(var f=new GCNC()){if(args.Length==1&&args[0]=="--smoke")return;
if(args.Length==1&&args[0]=="--test"){try{
var p=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"test.gcnc");
var report=f.Run("verify "+Q(p)+" "+Reference(p));
if(!report.Contains("57a7a22d49f3ca534f6888cee824996ea0bd888be06ec7516e8d30fa3e984114"))Environment.ExitCode=2;
}catch{Environment.ExitCode=1;}return;}Application.Run(f);}}
}
