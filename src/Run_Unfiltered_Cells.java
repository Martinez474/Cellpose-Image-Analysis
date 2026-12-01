import ij.IJ;
import ij.io.DirectoryChooser;
import ij.plugin.PlugIn;
import java.io.File;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/** Compile-and-Run entry point sharing the detector with Run_Prominent_Cells. */
public class Run_Unfiltered_Cells implements PlugIn {
    public void run(String arg) {
        try {
            Path project = findProject();
            if (project == null) return;
            Path destination = project.resolve("bin/unfiltered-launcher");
            Files.createDirectories(destination);
            String imagej = Paths.get(IJ.class.getProtectionDomain().getCodeSource().getLocation().toURI()).toString();
            Process process = new ProcessBuilder("javac", "-cp",
                    System.getProperty("java.class.path") + File.pathSeparator + imagej,
                    "-d", destination.toString(),
                    project.resolve("src/Run_Prominent_Cells.java").toString())
                    .redirectErrorStream(true).start();
            String log = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            if (process.waitFor() != 0) throw new Exception("Launcher compilation failed:\n" + log);
            // A fresh loader avoids stale launcher classes already loaded by ImageJ.
            try (URLClassLoader loader = new URLClassLoader(new URL[] {destination.toUri().toURL()},
                    Run_Unfiltered_Cells.class.getClassLoader()) {
                protected synchronized Class<?> loadClass(String name, boolean resolve) throws ClassNotFoundException {
                    if (!name.startsWith("Run_Prominent_Cells")) return super.loadClass(name, resolve);
                    Class<?> loaded = findLoadedClass(name);
                    if (loaded == null) loaded = findClass(name);
                    if (resolve) resolveClass(loaded);
                    return loaded;
                }
            }) {
                PlugIn launcher = (PlugIn) loader.loadClass("Run_Prominent_Cells").getDeclaredConstructor().newInstance();
                launcher.run("unfiltered");
            }
        } catch (Exception error) {
            IJ.showMessage("Cells Without Classifier", error.toString());
            IJ.log(error.toString());
        }
    }

    private static Path findProject() throws Exception {
        Path[] starts = {Paths.get(System.getProperty("user.dir")),
                Paths.get(Run_Unfiltered_Cells.class.getProtectionDomain().getCodeSource().getLocation().toURI())};
        for (Path start : starts) {
            for (Path p = start; p != null; p = p.getParent()) {
                if (Files.isRegularFile(p.resolve("src/Run_Prominent_Cells.java"))
                        && Files.isRegularFile(p.resolve("predict.py"))) return p;
            }
        }
        String selected = new DirectoryChooser("Select Cellpose-Image-Analysis project folder").getDirectory();
        if (selected == null) return null;
        Path project = Paths.get(selected).toAbsolutePath();
        if (!Files.isRegularFile(project.resolve("src/Run_Prominent_Cells.java"))) {
            throw new Exception("The selected folder does not contain src/Run_Prominent_Cells.java");
        }
        return project;
    }
}
