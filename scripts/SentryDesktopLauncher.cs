// scripts/SentryDesktopLauncher.cs
// Compiled with Windows .NET csc.exe (/target:winexe) into SENTRY_Parking_Studio.exe.
// Launches the SENTRY Parking Occupancy & 10-Camera Live CCTV Studio in ONE single window
// with zero background console window, and exits cleanly as soon as that window is closed.

using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("SENTRY Parking AI & CCTV Studio")]
[assembly: AssemblyProduct("SENTRY Parking Occupancy Desktop Application")]
[assembly: AssemblyVersion("3.0.0.0")]

namespace SentryDesktop
{
    internal static class Program
    {
        private static string FindRepoRoot(string baseDir)
        {
            string direct = Path.Combine(baseDir, "scripts", "launch_ui.py");
            if (File.Exists(direct))
            {
                return baseDir;
            }
            string nested = Path.Combine(baseDir, "ai_services", "parking_occupancy", "scripts", "launch_ui.py");
            if (File.Exists(nested))
            {
                return Path.Combine(baseDir, "ai_services", "parking_occupancy");
            }
            DirectoryInfo cur = new DirectoryInfo(baseDir);
            for (int i = 0; i < 4 && cur != null; i++)
            {
                string cand1 = Path.Combine(cur.FullName, "scripts", "launch_ui.py");
                if (File.Exists(cand1)) return cur.FullName;
                string cand2 = Path.Combine(cur.FullName, "ai_services", "parking_occupancy", "scripts", "launch_ui.py");
                if (File.Exists(cand2)) return Path.Combine(cur.FullName, "ai_services", "parking_occupancy");
                cur = cur.Parent;
            }
            return baseDir;
        }

        private static string FindPythonExecutable()
        {
            string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string[] candidates = new string[]
            {
                Path.Combine(localAppData, @"Python\pythoncore-3.14-64\python.exe"),
                "python.exe"
            };
            foreach (string c in candidates)
            {
                if (Path.IsPathRooted(c) && File.Exists(c))
                {
                    return c;
                }
            }
            return "python.exe";
        }

        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                string repoRoot = FindRepoRoot(baseDir);
                string launchScript = Path.Combine(repoRoot, "scripts", "launch_ui.py");

                if (!File.Exists(launchScript))
                {
                    MessageBox.Show(
                        "Could not locate scripts\\launch_ui.py relative to:\n" + baseDir,
                        "SENTRY Parking Studio Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                string pyExe = FindPythonExecutable();
                string extraArgs = args.Length > 0 ? " " + string.Join(" ", args) : "";

                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = pyExe,
                    Arguments = "\"" + launchScript + "\" --desktop-app" + extraArgs,
                    WorkingDirectory = repoRoot,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };

                string srcDir = Path.Combine(repoRoot, "src");
                string existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH") ?? "";
                psi.EnvironmentVariables["PYTHONPATH"] = string.IsNullOrEmpty(existingPyPath)
                    ? srcDir
                    : srcDir + Path.PathSeparator + existingPyPath;

                using (Process proc = new Process())
                {
                    proc.StartInfo = psi;
                    proc.OutputDataReceived += (s, e) => { };
                    proc.ErrorDataReceived += (s, e) => { };
                    if (!proc.Start())
                    {
                        return 1;
                    }
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();
                    proc.WaitForExit();
                    return proc.ExitCode;
                }
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Failed to start SENTRY Parking Studio:\n" + ex.Message,
                    "SENTRY Parking Studio Error",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }
    }
}
