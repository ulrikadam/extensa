// Windows front end for the Vulkan build: starts and stops "extensa serve" and
// chats with it. Needs only the .NET Framework that ships with Windows, whose
// compiler is limited to C# 5. Place the program next to extensa.exe.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Shapes;
using Path = System.IO.Path;

[assembly: AssemblyTitle("Extensa")]
[assembly: AssemblyProduct("Extensa")]

namespace Extensa
{
    // The engine process. It must end through Ctrl+C, so that it can record its
    // expert profile, and must never outlive the launcher with 13 GiB of VRAM.
    sealed class Engine
    {
        [DllImport("kernel32.dll", SetLastError = true)] static extern bool AttachConsole(uint pid);
        [DllImport("kernel32.dll")] static extern bool FreeConsole();
        [DllImport("kernel32.dll")] static extern bool GenerateConsoleCtrlEvent(uint type, uint group);
        [DllImport("kernel32.dll")] static extern bool SetConsoleCtrlHandler(IntPtr handler, bool add);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr security, string name);
        [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int kind, ref JobLimits info, int size);
        [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

        // JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        [StructLayout(LayoutKind.Sequential)]
        struct JobLimits
        {
            public long ProcessTime, JobTime;
            public uint Flags;
            public UIntPtr MinWorkingSet, MaxWorkingSet;
            public uint ActiveProcesses;
            public UIntPtr Affinity;
            public uint Priority, Scheduling;
            public ulong ReadOps, WriteOps, OtherOps, ReadBytes, WriteBytes, OtherBytes;
            public UIntPtr ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
        }

        static readonly IntPtr job = CreateJob();
        Process process;

        static IntPtr CreateJob()
        {
            IntPtr handle = CreateJobObject(IntPtr.Zero, null);
            var limits = new JobLimits { Flags = 0x2000 };  // kill on close
            SetInformationJobObject(handle, 9, ref limits, Marshal.SizeOf(typeof(JobLimits)));
            return handle;
        }

        public bool Running { get { return process != null && !process.HasExited; } }

        // Both callbacks run on worker threads.
        public void Start(string exe, string arguments, Action<string> line, Action<int> exited)
        {
            var p = new Process
            {
                StartInfo = new ProcessStartInfo(exe, arguments)
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardError = true,
                    RedirectStandardOutput = true,
                    StandardErrorEncoding = Encoding.UTF8,
                    StandardOutputEncoding = Encoding.UTF8,
                    WorkingDirectory = Path.GetDirectoryName(exe)
                }
            };
            DataReceivedEventHandler receive = (s, e) => { if (e.Data != null) line(e.Data); };
            p.OutputDataReceived += receive;
            p.ErrorDataReceived += receive;
            SetConsoleCtrlHandler(IntPtr.Zero, false);  // a child inherits "ignore Ctrl+C", which would defeat Stop()
            p.Start();
            AssignProcessToJobObject(job, p.Handle);
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            process = p;
            Task.Run(() =>
            {
                p.WaitForExit();  // also waits for the last lines
                exited(p.ExitCode);
            });
        }

        public Task Stop()
        {
            var p = process;
            return Task.Run(() =>
            {
                if (p == null || p.HasExited) return;
                FreeConsole();
                if (AttachConsole((uint)p.Id))
                {
                    SetConsoleCtrlHandler(IntPtr.Zero, true);
                    GenerateConsoleCtrlEvent(0, 0);
                    p.WaitForExit(1000);  // the event must reach this process while it ignores it
                    FreeConsole();
                    SetConsoleCtrlHandler(IntPtr.Zero, false);
                }
                // A long prompt is only interrupted between two windows.
                if (!p.WaitForExit(30000)) p.Kill();
            });
        }
    }

    sealed class Choice
    {
        public string Label, Value;
        public Choice(string label, string value) { Label = label; Value = value; }
        public override string ToString() { return Label; }
    }

    enum State { Stopped, Loading, Ready, Asleep, Stopping, Failed }

    sealed class Launcher
    {
        static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;
        static readonly string SettingsPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "extensa", "launcher.ini");

        readonly Window window;
        readonly Ellipse stateDot;
        readonly TextBlock stateText, stateDetail, temperatureText, engineHint;
        readonly Button powerButton, browseButton, draftButton, copyButton, sendButton, newButton;
        readonly ComboBox effortBox, lengthBox, contextBox, sleepBox;
        readonly Slider temperatureSlider;
        readonly TextBox modelBox, draftBox, slotsBox, portBox, addressBox, inputBox, logBox;
        readonly TextBlock effortHint, temperatureHint, welcomeHint, placeholder;
        readonly Button themeButton;
        readonly ScrollViewer chatScroll, welcome;
        readonly StackPanel engineSettings, chatPanel;

        readonly Engine engine = new Engine();
        readonly HttpClient http = new HttpClient(new HttpClientHandler { UseProxy = false }) { Timeout = Timeout.InfiniteTimeSpan };
        readonly JavaScriptSerializer json = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
        readonly List<Dictionary<string, object>> history = new List<Dictionary<string, object>>();
        State state;
        string gpu = "", problem = "";
        CancellationTokenSource answering;  // null when no answer is being written
        bool closing, dark = true;

        T Find<T>(string name) where T : class { return (T)window.FindName(name); }

        Launcher()
        {
            using (var xaml = Assembly.GetExecutingAssembly().GetManifestResourceStream("Launcher.xaml"))
                window = (Window)XamlReader.Load(xaml);
            stateDot = Find<Ellipse>("StateDot");
            stateText = Find<TextBlock>("StateText");
            stateDetail = Find<TextBlock>("StateDetail");
            temperatureText = Find<TextBlock>("TemperatureText");
            engineHint = Find<TextBlock>("EngineHint");
            powerButton = Find<Button>("PowerButton");
            browseButton = Find<Button>("BrowseButton");
            draftButton = Find<Button>("DraftButton");
            copyButton = Find<Button>("CopyButton");
            sendButton = Find<Button>("SendButton");
            newButton = Find<Button>("NewButton");
            effortBox = Find<ComboBox>("EffortBox");
            lengthBox = Find<ComboBox>("LengthBox");
            contextBox = Find<ComboBox>("ContextBox");
            sleepBox = Find<ComboBox>("SleepBox");
            temperatureSlider = Find<Slider>("TemperatureSlider");
            modelBox = Find<TextBox>("ModelBox");
            draftBox = Find<TextBox>("DraftBox");
            slotsBox = Find<TextBox>("SlotsBox");
            portBox = Find<TextBox>("PortBox");
            addressBox = Find<TextBox>("AddressBox");
            inputBox = Find<TextBox>("InputBox");
            logBox = Find<TextBox>("LogBox");
            effortHint = Find<TextBlock>("EffortHint");
            temperatureHint = Find<TextBlock>("TemperatureHint");
            welcomeHint = Find<TextBlock>("WelcomeHint");
            placeholder = Find<TextBlock>("Placeholder");
            themeButton = Find<Button>("ThemeButton");
            chatScroll = Find<ScrollViewer>("ChatScroll");
            welcome = Find<ScrollViewer>("Welcome");
            engineSettings = Find<StackPanel>("EngineSettings");
            chatPanel = Find<StackPanel>("ChatPanel");

            Fill(effortBox, "Aucune", "off", "Légère", "low", "Moyenne", "medium", "Poussée", "high");
            Fill(lengthBox, "Courte (500 tokens)", "500", "Normale (2 000 tokens)", "2000", "Longue (4 000 tokens)", "4000",
                 "Très longue (8 000 tokens)", "8000");
            Fill(contextBox, "Courte (8 000 tokens)", "8192", "Normale (32 000 tokens)", "32768",
                 "Longue (64 000 tokens)", "65536", "Très longue (128 000 tokens)", "131072");
            Fill(sleepBox, "10 minutes sans question", "600", "30 minutes sans question", "1800", "Jamais", "0");
            effortBox.SelectionChanged += (s, e) => effortHint.Text = EffortHints[Value(effortBox)];
            temperatureSlider.ValueChanged += (s, e) =>
            {
                double t = temperatureSlider.Value;
                temperatureText.Text = t.ToString("0.0");
                temperatureHint.Text = t < 0.35 ? "Réponses régulières. Pour les faits, le code et les traductions."
                                     : t < 0.95 ? "Bon équilibre entre régularité et variété."
                                                : "Pour les idées et les histoires. Plus de surprises, et plus d’erreurs.";
            };
            portBox.TextChanged += (s, e) => addressBox.Text = "http://127.0.0.1:" + portBox.Text.Trim() + "/v1";
            temperatureSlider.Value = 1;  // so that loading 0 also raises the event
            LoadSettings();
            ApplyTheme();

            string[] pages = { "Chat", "Settings", "Help", "Log" };
            foreach (var name in pages)
            {
                var page = Find<FrameworkElement>(name + "Page");
                var nav = Find<RadioButton>(name + "Nav");
                nav.Checked += (s, e) => page.Visibility = Visibility.Visible;
                nav.Unchecked += (s, e) => page.Visibility = Visibility.Collapsed;
            }
            Find<RadioButton>("ChatNav").Checked += (s, e) => window.Dispatcher.BeginInvoke(new Action(() => inputBox.Focus()));
            foreach (Button example in Find<StackPanel>("Examples").Children)
                example.Click += (s, e) =>
                {
                    inputBox.Text = (string)((Button)s).Content;
                    inputBox.CaretIndex = inputBox.Text.Length;
                    inputBox.Focus();
                };
            themeButton.Click += (s, e) => { dark = !dark; ApplyTheme(); };
            window.SourceInitialized += (s, e) => ApplyTheme();  // the title bar needs a window handle
            // The wheel scrolls the chat even over a message, and clicking a long message must not scroll to its top.
            chatScroll.PreviewMouseWheel += (s, e) => { chatScroll.ScrollToVerticalOffset(chatScroll.VerticalOffset - e.Delta); e.Handled = true; };
            chatPanel.RequestBringIntoView += (s, e) => e.Handled = !(e.OriginalSource is Button);
            powerButton.Click += (s, e) => { if (engine.Running) StopEngine(); else StartEngine(); };
            browseButton.Click += (s, e) => Browse(modelBox, "Qwen4-35B-A3B-NVFP4");
            draftButton.Click += (s, e) => Browse(draftBox, "Qwen4-35B-A3B-Dflash2");
            foreach (var box in new[] { modelBox, draftBox })
            {
                // Long paths differ at the end: show it, and the whole path on hover.
                var path = box;
                Action end = () => window.Dispatcher.BeginInvoke(System.Windows.Threading.DispatcherPriority.Background, new Action(() =>
                {
                    path.ToolTip = path.Text.Length > 0 ? path.Text : null;
                    if (!path.IsKeyboardFocused) path.ScrollToHorizontalOffset(path.ExtentWidth);
                }));
                path.TextChanged += (s, e) => end();
                path.LostKeyboardFocus += (s, e) => end();
                path.IsVisibleChanged += (s, e) => end();
            }
            copyButton.Click += (s, e) => Copy(copyButton, addressBox.Text);
            newButton.Click += (s, e) => NewChat();
            sendButton.Click += (s, e) => { if (answering != null) answering.Cancel(); else Send(); };
            inputBox.TextChanged += (s, e) => Refresh();
            inputBox.PreviewKeyDown += (s, e) =>
            {
                if (e.Key != Key.Enter || (Keyboard.Modifiers & ModifierKeys.Shift) != 0) return;
                e.Handled = true;
                if (answering == null && sendButton.IsEnabled) Send();
            };
            window.Closing += (s, e) =>
            {
                SaveSettings();
                if (!engine.Running) return;
                e.Cancel = true;  // closes once the engine has stopped
                closing = true;
                if (state != State.Stopping) StopEngine();
            };
            NewChat();
            SetState(State.Stopped);
        }

        static void Fill(ComboBox box, params string[] labelsAndValues)
        {
            for (int i = 0; i < labelsAndValues.Length; i += 2) box.Items.Add(new Choice(labelsAndValues[i], labelsAndValues[i + 1]));
        }

        static string Value(ComboBox box) { return ((Choice)box.SelectedItem).Value; }

        static void Select(ComboBox box, string value, string fallback)
        {
            foreach (var wanted in new[] { fallback, value })
                foreach (Choice c in box.Items)
                    if (c.Value == wanted) box.SelectedItem = c;
        }

        static readonly Dictionary<string, string> EffortHints = new Dictionary<string, string>
        {
            { "off", "Répond tout de suite. Pour les questions simples." },
            { "low", "Réfléchit un peu avant de répondre. Convient à la plupart des questions." },
            { "medium", "Prend plus de temps. Pour les questions en plusieurs étapes." },
            { "high", "Pour le code, les maths et les problèmes difficiles. Plus lent à répondre." }
        };

        // ---- Theme ----

        [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int value, int size);

        // Name, dark color, light color.
        static readonly string[] Palette =
        {
            "Ground", "#151A1B", "#F4F7F6", "Panel", "#1C2324", "#FFFFFF", "Raised", "#273133", "#E8EEEC", "Field", "#151A1B", "#F4F7F6",
            "Line", "#3A4749", "#CDD7D3", "Code", "#222B2D", "#E9EFEC", "Ink", "#E6ECEB", "#1A2220", "Muted", "#A3B0AF", "#53605C",
            "Accent", "#5CC4AB", "#0F6B5C", "AccentInk", "#0C1B17", "#FFFFFF", "Good", "#5FD08A", "#178A4C", "Warn", "#E8B04A", "#B87700",
            "Bad", "#F0776A", "#C0392B", "Sleep", "#7FB0E8", "#2F6FB0", "Off", "#7C8988", "#8A9692"
        };

        void ApplyTheme()
        {
            for (int i = 0; i < Palette.Length; i += 3)
                window.Resources[Palette[i]] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(Palette[i + (dark ? 1 : 2)]));
            themeButton.Content = dark ? "Passer en mode clair" : "Passer en mode sombre";
            var handle = new System.Windows.Interop.WindowInteropHelper(window).Handle;
            if (handle == IntPtr.Zero) return;
            // Older versions of Windows refuse these attributes and keep their usual title bar.
            var ground = ((SolidColorBrush)window.Resources["Ground"]).Color;
            int darkBar = dark ? 1 : 0, caption = ground.R | ground.G << 8 | ground.B << 16;
            DwmSetWindowAttribute(handle, 20, ref darkBar, 4);
            DwmSetWindowAttribute(handle, 35, ref caption, 4);
        }

        // ---- Settings ----

        void LoadSettings()
        {
            var saved = new Dictionary<string, string>();
            try
            {
                foreach (var line in File.ReadAllLines(SettingsPath))
                {
                    int eq = line.IndexOf('=');
                    if (eq > 0) saved[line.Substring(0, eq)] = line.Substring(eq + 1);
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            Func<string, string, string> get = (key, fallback) => saved.ContainsKey(key) ? saved[key] : fallback;
            Select(effortBox, get("effort", ""), "low");
            Select(lengthBox, get("length", ""), "2000");
            Select(contextBox, get("context", ""), "32768");
            Select(sleepBox, get("sleep", ""), "600");
            double t;
            temperatureSlider.Value = double.TryParse(get("temperature", ""), NumberStyles.Float, Invariant, out t) ? t : 0.7;
            modelBox.Text = get("model", FindModel("Qwen4-35B-A3B-NVFP4", "tiktoken.model"));
            draftBox.Text = get("dflash", FindModel("Qwen4-35B-A3B-Dflash2", "model.safetensors"));  // empty: none
            slotsBox.Text = get("slots", "");
            portBox.Text = get("port", "8087");
            dark = get("theme", "dark") != "light";
        }

        void SaveSettings()
        {
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(SettingsPath));
                File.WriteAllLines(SettingsPath, new[]
                {
                    "effort=" + Value(effortBox), "length=" + Value(lengthBox), "context=" + Value(contextBox),
                    "sleep=" + Value(sleepBox), "temperature=" + temperatureSlider.Value.ToString("0.0", Invariant),
                    "model=" + modelBox.Text.Trim(), "dflash=" + draftBox.Text.Trim(), "slots=" + slotsBox.Text.Trim(), "port=" + portBox.Text.Trim(),
                    "theme=" + (dark ? "dark" : "light")
                });
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        static string FindModel(string name, string file)
        {
            foreach (var drive in DriveInfo.GetDrives())
            {
                if (drive.DriveType != DriveType.Fixed) continue;
                var path = Path.Combine(drive.Name, "Models", name);
                if (File.Exists(Path.Combine(path, file))) return path;
            }
            return "";
        }

        static void Browse(TextBox box, string name)
        {
            using (var dialog = new System.Windows.Forms.FolderBrowserDialog())
            {
                dialog.Description = "Dossier qui contient le modèle " + name;
                dialog.SelectedPath = box.Text;
                if (dialog.ShowDialog() == System.Windows.Forms.DialogResult.OK) box.Text = dialog.SelectedPath;
            }
        }

        static void Copy(Button button, string text)
        {
            try
            {
                Clipboard.SetText(text);
                button.Content = "Copié";
            }
            catch (ExternalException) { button.Content = "Réessayer"; }  // another program holds the clipboard
        }

        // ---- Engine ----

        void SetState(State next)
        {
            state = next;
            string[] names = { "Arrêté", "Chargement…", "Prêt", "En veille", "Arrêt en cours…", "Le moteur s’est arrêté" };
            string[] colors = { "Off", "Warn", "Good", "Sleep", "Warn", "Bad" };
            stateText.Text = names[(int)next];
            stateDot.SetResourceReference(Shape.FillProperty, colors[(int)next]);
            switch (next)
            {
                case State.Stopped: Detail("Le modèle occupera environ 13 Gio de mémoire graphique."); break;
                case State.Loading: Detail("Le modèle se charge, environ cinq secondes."); break;
                case State.Ready: Detail(gpu); break;
                case State.Asleep: Detail("Carte graphique libérée. Le modèle se rechargera à la prochaine question."); break;
                case State.Stopping: Detail("Le moteur enregistre son profil d’usage."); break;
                case State.Failed: Detail(problem); break;
            }
            Refresh();
        }

        void Detail(string text) { stateDetail.Text = text; }

        void Refresh()
        {
            bool on = engine.Running, usable = state == State.Ready || state == State.Asleep;
            powerButton.Content = on ? "Arrêter le moteur" : "Démarrer le moteur";
            powerButton.IsEnabled = state != State.Stopping;
            powerButton.Style = (Style)window.FindResource(on ? typeof(Button) : (object)"Primary");
            engineSettings.IsEnabled = !on;
            engineHint.Text = on ? "Arrêtez le moteur pour changer ces réglages." : "Pris en compte au démarrage du moteur.";
            sendButton.Content = answering != null ? "Interrompre" : "Envoyer";
            sendButton.IsEnabled = answering != null || (usable && inputBox.Text.Trim().Length > 0);
            bool empty = chatPanel.Children.Count == 0;
            newButton.IsEnabled = answering == null;
            newButton.Visibility = empty ? Visibility.Hidden : Visibility.Visible;
            welcome.Visibility = empty ? Visibility.Visible : Visibility.Collapsed;
            welcomeHint.Text = usable ? "Écrivez ci-dessous, ou partez d’un exemple."
                             : state == State.Loading ? "Le modèle se charge. Vous pouvez déjà écrire votre question."
                                                      : "Démarrez d’abord le moteur, à gauche. Vous pouvez déjà écrire votre question, ou partir d’un exemple.";
            placeholder.Visibility = inputBox.Text.Length == 0 ? Visibility.Visible : Visibility.Collapsed;
        }

        void Fail(string message)
        {
            problem = message;
            SetState(State.Failed);
            stateText.Text = "Démarrage impossible";
        }

        static string Folder(TextBox box) { return box.Text.Trim().Trim('"').TrimEnd('\\', '/'); }

        void StartEngine()
        {
            var exe = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "extensa.exe");
            var model = Folder(modelBox);
            var draft = Folder(draftBox);
            int port, slots = 0;
            if (!File.Exists(exe)) { Fail("extensa.exe doit se trouver dans le même dossier que ce programme."); return; }
            if (!File.Exists(Path.Combine(model + "\\", "tiktoken.model"))) { Fail("Ce dossier ne contient pas le modèle. Vérifiez « Dossier du modèle » dans Réglages."); return; }
            if (draft.Length > 0 && !File.Exists(Path.Combine(draft + "\\", "model.safetensors"))) { Fail("Ce dossier ne contient pas DFlash2. Corrigez ou videz « Accélération DFlash2 » dans Réglages."); return; }
            if (!int.TryParse(portBox.Text.Trim(), out port) || port < 1 || port > 65535) { Fail("Le port doit être un nombre entre 1 et 65535."); return; }
            if (slotsBox.Text.Trim().Length > 0 && (!int.TryParse(slotsBox.Text.Trim(), out slots) || slots < 256 || slots > 10240))
            {
                Fail("Le nombre d’experts doit être compris entre 256 et 10 240, ou laissé vide.");
                return;
            }
            try
            {
                var probe = new TcpListener(IPAddress.Loopback, port) { ExclusiveAddressUse = true };
                probe.Start();
                probe.Stop();
            }
            catch (SocketException)
            {
                Fail("Le port " + port + " est déjà utilisé. Extensa tourne peut-être déjà dans une autre fenêtre.");
                return;
            }
            SaveSettings();
            // Effort and temperature are only defaults for other programs. The chat sends its own.
            var arguments = "serve \"" + model + "\" --port " + port + " --ctx " + Value(contextBox) + " --idle-sleep " + Value(sleepBox) +
                            " --effort " + Value(effortBox) + " --temp " + temperatureSlider.Value.ToString("0.0", Invariant) +
                            (slots > 0 ? " --expert-slots " + slots : "") + (draft.Length > 0 ? " --dflash \"" + draft + "\"" : "");
            logBox.Clear();
            gpu = "";
            problem = "";
            Log("> extensa " + arguments);
            try
            {
                engine.Start(exe, arguments, line => window.Dispatcher.BeginInvoke(new Action(() => OnLine(line))),
                             code => window.Dispatcher.BeginInvoke(new Action(() => OnExit(code))));
                SetState(State.Loading);
            }
            catch (System.ComponentModel.Win32Exception e) { Fail(e.Message); }
        }

        async void StopEngine()
        {
            if (answering != null) answering.Cancel();
            SetState(State.Stopping);
            await engine.Stop();  // OnExit() reports the result
        }

        void Log(string line)
        {
            if (logBox.LineCount > 3000) logBox.Clear();
            logBox.AppendText(line + "\n");
            logBox.ScrollToEnd();
        }

        void OnLine(string line)
        {
            Log(line);
            if (state == State.Stopping) return;
            Match m;
            if ((m = Regex.Match(line, @"^\[extensa\] (.+?) \| ready in")).Success)
            {
                gpu = Regex.Replace(m.Groups[1].Value, @"\s+", " ");
                if (state == State.Asleep) SetState(State.Ready);
            }
            else if (line.Contains("listening on")) SetState(State.Ready);
            else if (line.Contains("idle: releasing VRAM")) SetState(State.Asleep);
            else if ((m = Regex.Match(line, @"^\[extensa\] (\d+) experts preloaded")).Success) Detail(gpu + "\n" + m.Groups[1].Value + " experts préchargés");
            else if ((m = Regex.Match(line, @"gen=(\d+) \(([\d.]+) tok/s")).Success)
                Detail(gpu + "\nDernière réponse : " + m.Groups[1].Value + " tokens, " +
                       Math.Round(double.Parse(m.Groups[2].Value, Invariant)) + " par seconde");
            else if (line.Contains("error")) problem = line;
        }

        void OnExit(int code)
        {
            bool expected = state == State.Stopping;
            Log(expected ? "> moteur arrêté" : "> moteur arrêté avec le code " + code);
            if (expected) SetState(State.Stopped);
            else
            {
                if (problem.Contains("DFlash2 drafter")) problem = "DFlash2 ne se charge pas. Vérifiez son dossier dans Réglages, ou videz le champ pour démarrer sans lui.";
                else if (problem.Contains("load error")) problem = "Chargement impossible. Fermez les logiciels qui utilisent la carte graphique, ou réduisez le nombre d’experts dans Réglages.";
                if (problem.Length == 0) problem = "Le Journal contient les derniers messages.";
                SetState(State.Failed);
            }
            if (closing) window.Close();
        }

        // ---- Chat ----

        void NewChat()
        {
            history.Clear();
            chatPanel.Children.Clear();
            Refresh();
            inputBox.Focus();
        }

        void AddQuestion(string text)
        {
            var box = new TextBox { Text = text, IsReadOnly = true, IsTabStop = false, TextWrapping = TextWrapping.Wrap, FontSize = 15, Padding = new Thickness(0), BorderThickness = new Thickness(0), Background = Brushes.Transparent };
            var bubble = new Border { Child = box, CornerRadius = new CornerRadius(12), Padding = new Thickness(14, 10, 14, 10), Margin = new Thickness(90, 18, 0, 14), HorizontalAlignment = HorizontalAlignment.Right };
            bubble.SetResourceReference(Border.BackgroundProperty, "Raised");
            chatPanel.Children.Add(bubble);
        }

        FlowDocument AddAnswer()
        {
            var document = new FlowDocument { PagePadding = new Thickness(0), FontFamily = window.FontFamily, FontSize = 15, LineHeight = 23 };
            document.SetResourceReference(FlowDocument.ForegroundProperty, "Ink");
            chatPanel.Children.Add(new RichTextBox { Document = document });
            return document;
        }

        void AddNote(string text)
        {
            chatPanel.Children.Add(new TextBlock { Text = text, Style = (Style)window.FindResource("Hint"), Margin = new Thickness(0, 4, 0, 4) });
        }

        void AddCopyButton(string text)
        {
            var button = new Button { Content = "Copier la réponse", Style = (Style)window.FindResource("Quiet"), HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(-9, 0, 0, 0) };
            button.Click += (s, e) => Copy(button, text);
            chatPanel.Children.Add(button);
        }

        bool AtEnd() { return chatScroll.VerticalOffset >= chatScroll.ScrollableHeight - 40; }

        async void Send()
        {
            var question = inputBox.Text.Trim();
            inputBox.Clear();
            history.Add(new Dictionary<string, object> { { "role", "user" }, { "content", question } });
            AddQuestion(question);
            var document = AddAnswer();
            var waiting = new Run(state == State.Asleep ? "Le modèle se recharge…" : "Lecture de la question…");
            waiting.SetResourceReference(TextElement.ForegroundProperty, "Muted");
            document.Blocks.Add(new Paragraph(waiting) { Margin = new Thickness(0) });
            chatScroll.ScrollToEnd();

            var answer = new StringBuilder();
            var sinceRender = new Stopwatch();
            string error = null, finish = null;
            var cancel = answering = new CancellationTokenSource();
            Refresh();
            try
            {
                var request = new Dictionary<string, object>
                {
                    { "messages", history }, { "stream", true }, { "max_tokens", int.Parse(Value(lengthBox)) },
                    { "temperature", Math.Round(temperatureSlider.Value, 1) }, { "reasoning_effort", Value(effortBox) }
                };
                var message = new HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:" + portBox.Text.Trim() + "/v1/chat/completions")
                {
                    Content = new StringContent(json.Serialize(request), Encoding.UTF8, "application/json")
                };
                using (var response = await http.SendAsync(message, HttpCompletionOption.ResponseHeadersRead, cancel.Token))
                using (var stream = await response.Content.ReadAsStreamAsync())
                using (cancel.Token.Register(response.Dispose))  // reads do not observe the token
                using (var reader = new StreamReader(stream, Encoding.UTF8))
                {
                    if (!response.IsSuccessStatusCode) error = ErrorIn(await reader.ReadToEndAsync()) ?? "erreur " + (int)response.StatusCode;
                    string line;
                    while (error == null && (line = await reader.ReadLineAsync()) != null)
                    {
                        if (!line.StartsWith("data: ") || line == "data: [DONE]") continue;
                        var data = line.Substring(6);
                        if ((error = ErrorIn(data)) != null) break;
                        var choices = Get(json.DeserializeObject(data), "choices") as IList;
                        if (choices == null || choices.Count == 0) continue;
                        finish = Get(choices[0], "finish_reason") as string ?? finish;
                        var delta = Get(choices[0], "delta");
                        var text = Get(delta, "content") as string;
                        if (string.IsNullOrEmpty(text))
                        {
                            if (Get(delta, "reasoning_content") != null && answer.Length == 0) waiting.Text = "Réflexion en cours…";
                            continue;
                        }
                        answer.Append(answer.Length == 0 ? text.TrimStart() : text);
                        // Laying out the whole answer for each token would fall behind on long ones.
                        if (answer.Length == 0 || (sinceRender.IsRunning && sinceRender.ElapsedMilliseconds < 120)) continue;
                        Render(document, answer.ToString());
                        sinceRender.Restart();
                    }
                }
            }
            catch (Exception e)
            {
                // A cancelled read fails in several ways, all of them expected.
                if (!cancel.IsCancellationRequested) error = e is HttpRequestException || e is IOException ? "le moteur ne répond plus" : e.Message;
            }
            answering = null;

            bool atEnd = AtEnd();
            if (answer.Length > 0)
            {
                Render(document, answer.ToString());
                history.Add(new Dictionary<string, object> { { "role", "assistant" }, { "content", answer.ToString() } });
            }
            else
            {
                chatPanel.Children.RemoveAt(chatPanel.Children.Count - 1);
                history.RemoveAt(history.Count - 1);  // the question can be asked again
            }
            string note = null;
            if (cancel.IsCancellationRequested) note = "Réponse interrompue.";
            else if (error != null) note = error.Contains("exceeds context") ? "La discussion est trop longue. Commencez-en une nouvelle, ou augmentez la mémoire de la discussion dans Réglages."
                                                                         : "La réponse a échoué : " + error;
            else if (finish == "length") note = answer.Length > 0 ? "Réponse coupée : elle a atteint la longueur maximale. Écrivez « continue » pour la suite."
                                                                  : "La réflexion a occupé toute la longueur maximale. Augmentez-la, ou réduisez la réflexion dans Réglages.";
            if (note != null) AddNote(note);
            if (answer.Length > 0) AddCopyButton(answer.ToString());
            else if (inputBox.Text.Length == 0) inputBox.Text = question;
            if (atEnd) chatScroll.ScrollToEnd();
            Refresh();
            if (inputBox.IsVisible) inputBox.Focus();
        }

        void Render(FlowDocument document, string text)
        {
            bool follow = AtEnd();
            document.Blocks.Clear();
            document.Blocks.AddRange(Markdown(text));
            if (follow) chatScroll.ScrollToEnd();
        }

        static object Get(object node, string key)
        {
            var map = node as IDictionary<string, object>;
            object value;
            return map != null && map.TryGetValue(key, out value) ? value : null;
        }

        string ErrorIn(string body)
        {
            try { return Get(Get(json.DeserializeObject(body), "error"), "message") as string; }
            catch (ArgumentException) { return null; }
        }

        // The subset of Markdown that the model uses most: headings, lists, tables, bold, italics, code.
        static List<Block> Markdown(string text)
        {
            var blocks = new List<Block>();
            Paragraph code = null;
            var lines = text.Replace("\r", "").Split('\n');
            for (int i = 0; i < lines.Length; i++)
            {
                var line = lines[i].TrimEnd();
                if (line.TrimStart().StartsWith("```"))
                {
                    if (code != null) { code = null; continue; }
                    code = new Paragraph { FontFamily = new FontFamily("Consolas"), FontSize = 14, LineHeight = 20, Padding = new Thickness(14, 11, 14, 11), Margin = new Thickness(0, 6, 0, 12) };
                    code.SetResourceReference(TextElement.BackgroundProperty, "Code");
                    blocks.Add(code);
                    continue;
                }
                if (code != null)
                {
                    if (code.Inlines.Count > 0) code.Inlines.Add(new LineBreak());
                    code.Inlines.Add(new Run(line));
                    continue;
                }
                if (line.Length == 0) continue;
                if (line.TrimStart().StartsWith("|") && i + 1 < lines.Length && Regex.IsMatch(lines[i + 1], @"^\s*\|[\s:|-]*-[\s:|-]*$"))
                {
                    var rows = new List<string> { line };
                    for (i += 2; i < lines.Length && lines[i].TrimStart().StartsWith("|"); i++) rows.Add(lines[i]);
                    i--;
                    blocks.Add(TableOf(rows));
                    continue;
                }
                if (Regex.IsMatch(line, @"^\s*([-*_])(\s*\1){2,}$"))
                {
                    var rule = new Paragraph { BorderThickness = new Thickness(0, 1, 0, 0), FontSize = 1, LineHeight = 1, Margin = new Thickness(0, 12, 0, 12) };
                    rule.SetResourceReference(Block.BorderBrushProperty, "Line");
                    blocks.Add(rule);
                    continue;
                }
                var p = new Paragraph { Margin = new Thickness(0, 0, 0, 10) };
                Match m;
                if ((m = Regex.Match(line, @"^(#{1,6})\s+(.*)$")).Success)
                {
                    p.FontWeight = FontWeights.SemiBold;
                    p.FontSize = m.Groups[1].Length <= 2 ? 20 : 17;
                    p.LineHeight = 27;
                    p.Margin = new Thickness(0, blocks.Count == 0 ? 0 : 14, 0, 6);
                    line = m.Groups[2].Value;
                }
                else if ((m = Regex.Match(line, @"^(\s*)([-*•]|\d+[.)])\s+(.*)$")).Success)
                {
                    bool number = char.IsDigit(m.Groups[2].Value[0]);
                    p.Margin = new Thickness((number ? 24 : 20) + 9 * Math.Min(m.Groups[1].Length, 8), 0, 0, 5);
                    p.TextIndent = number ? -22 : -15;
                    p.Inlines.Add(new Run((number ? m.Groups[2].Value : "•") + "\u2002"));
                    line = m.Groups[3].Value;
                }
                AddInlines(p, line);
                blocks.Add(p);
            }
            return blocks;
        }

        static Table TableOf(List<string> rows)
        {
            var table = new Table { CellSpacing = 0, Margin = new Thickness(0, 6, 0, 12) };
            var group = new TableRowGroup();
            foreach (var source in rows)
            {
                var row = new TableRow();
                foreach (var text in source.Trim().Trim('|').Split('|'))
                {
                    var p = new Paragraph { Margin = new Thickness(0), TextAlignment = TextAlignment.Left };
                    AddInlines(p, text.Trim());
                    var cell = new TableCell(p) { Padding = new Thickness(0, 6, 14, 6), BorderThickness = new Thickness(0, 0, 0, 1) };
                    if (group.Rows.Count == 0) cell.FontWeight = FontWeights.SemiBold;
                    cell.SetResourceReference(TableCell.BorderBrushProperty, "Line");
                    row.Cells.Add(cell);
                }
                group.Rows.Add(row);
            }
            table.RowGroups.Add(group);
            return table;
        }

        static void AddInlines(Paragraph p, string line)
        {
            foreach (var part in Regex.Split(line, @"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*\*(?![\w*]))"))
            {
                if (part.Length == 0) continue;
                Run run;
                if (part.Length > 4 && part.StartsWith("**") && part.EndsWith("**"))
                    run = new Run(part.Substring(2, part.Length - 4)) { FontWeight = FontWeights.SemiBold };
                else if (part.Length > 2 && part[0] == '`' && part[part.Length - 1] == '`')
                {
                    run = new Run(part.Substring(1, part.Length - 2)) { FontFamily = new FontFamily("Consolas") };
                    run.SetResourceReference(TextElement.BackgroundProperty, "Code");
                }
                else if (part.Length > 2 && part[0] == '*' && part[1] != '*' && part[part.Length - 1] == '*')
                    run = new Run(part.Substring(1, part.Length - 2)) { FontStyle = FontStyles.Italic };
                else run = new Run(part);
                p.Inlines.Add(run);
            }
        }

        [STAThread]
        static void Main()
        {
            bool first;
            using (new Mutex(true, "ExtensaLauncher", out first))
            {
                if (!first)
                {
                    MessageBox.Show("Extensa est déjà ouvert.", "Extensa", MessageBoxButton.OK, MessageBoxImage.Information);
                    return;
                }
                ServicePointManager.Expect100Continue = false;
                new Application().Run(new Launcher().window);
            }
        }
    }
}
