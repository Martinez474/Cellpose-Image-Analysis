import ij.IJ;
import ij.io.DirectoryChooser;
import ij.plugin.PlugIn;
import java.io.File;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/** Separate entry point/build so the previously compiled baseline stays intact. */
public class Run_Prominent_Cells implements PlugIn {
    private static Path selectedProject;

    public void run(String arg) {
        try {
            Path project = findProject();
            if (project == null) return;
            build(project);
            PlugIn detector = newDetector(project);
            try {
                detector.run("unfiltered".equals(arg) ? "unfiltered" : "prominent");
            } finally {
                ((URLClassLoader) detector.getClass().getClassLoader()).close();
            }
        } catch (Exception error) {
            IJ.showMessage("Prominent Cell Detection", error.toString());
            IJ.log(error.toString());
        }
    }

    static PlugIn newDetector(Path project) throws Exception {
        URL[] urls = {project.resolve("bin/prominent").toUri().toURL(),
                      project.resolve("lib/gson-2.14.0.jar").toUri().toURL()};
        URLClassLoader loader = new URLClassLoader(urls, Run_Prominent_Cells.class.getClassLoader()) {
            @Override
            protected synchronized Class<?> loadClass(String name, boolean resolve) throws ClassNotFoundException {
                boolean local = name.equals("ProjectSettings") || name.equals("Prediction")
                        || name.equals("PredictionFile") || name.equals("JsonLoader")
                        || name.equals("RoiCreator") || name.startsWith("Run_AI_Detection");
                if (!local) return super.loadClass(name, resolve);
                Class<?> loaded = findLoadedClass(name);
                if (loaded == null) loaded = findClass(name);
                if (resolve) resolveClass(loaded);
                return loaded;
            }
        };
        try {
            return (PlugIn) loader.loadClass("Run_AI_Detection").getDeclaredConstructor().newInstance();
        } catch (Exception error) {
            loader.close();
            throw error;
        }
    }

    private static void build(Path project) throws Exception {
        Path destination = project.resolve("bin/prominent");
        Files.createDirectories(destination);
        List<String> command = new ArrayList<String>();
        command.add("javac");
        command.add("-cp");
        String imagej = Paths.get(IJ.class.getProtectionDomain().getCodeSource().getLocation().toURI()).toString();
        command.add(System.getProperty("java.class.path") + File.pathSeparator + imagej
                + File.pathSeparator + project.resolve("lib/gson-2.14.0.jar"));
        command.add("-d");
        command.add(destination.toString());
        for (String name : new String[] {"Run_AI_Detection", "Run_AI_DetectionEllipse", "ProjectSettings",
                "JsonLoader", "PredictionFile", "Prediction", "RoiCreator"}) {
            command.add(project.resolve("src/" + name + ".java").toString());
        }
        IJ.showStatus("Preparing prominent-cell detector...");
        Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
        String log = new String(process.getInputStream().readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
        if (process.waitFor() != 0) throw new Exception("Detector compilation failed:\n" + log);
    }

    private static Path findProject() throws Exception {
        if (selectedProject != null) return selectedProject;
        Path[] starts = {Paths.get(System.getProperty("user.dir")),
                Paths.get(Run_Prominent_Cells.class.getProtectionDomain().getCodeSource().getLocation().toURI())};
        for (Path start : starts) {
            for (Path p = start; p != null; p = p.getParent()) {
                if (Files.isRegularFile(p.resolve("predict.py")) && Files.isDirectory(p.resolve("src"))) {
                    selectedProject = p;
                    return p;
                }
            }
        }
        String selected = new DirectoryChooser("Select Cellpose-Image-Analysis project folder").getDirectory();
        if (selected == null) return null;
        selectedProject = Paths.get(selected).toAbsolutePath();
        if (!Files.isRegularFile(selectedProject.resolve("predict.py"))) {
            selectedProject = null;
            throw new Exception("The selected folder does not contain predict.py");
        }
        return selectedProject;
    }
}
