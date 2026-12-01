import ij.IJ;
import ij.ImagePlus;
import ij.gui.PolygonRoi;
import ij.gui.GenericDialog;
import ij.io.FileSaver;
import ij.io.DirectoryChooser;
import ij.plugin.PlugIn;
import ij.plugin.frame.RoiManager;

import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.ArrayList;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/** Image-only entry point for automatic prominent-cell detection or baseline Cellpose. */
public class Run_AI_Detection implements PlugIn {
    private static ProjectSettings settings;
    private static final long PREDICTION_TIMEOUT_MINUTES = 30;

    @Override
    public void run(String arg) {
        ImagePlus image = IJ.getImage();

        if (image == null) {
            IJ.showMessage("Run AI Detection", "No image is currently open.");
            return;
        }

        try {
            ensureSettings();
            validateAiFiles();
            if (image.getStackSize() != 1) {
                throw new Exception("Choose one 2D image plane before running cell detection.");
            }
            String pipeline;
            if ("prominent".equals(arg) || "cellpose".equals(arg) || "unfiltered".equals(arg)) {
                pipeline = arg;
            } else {
                GenericDialog dialog = new GenericDialog("Detect Cells");
                String[] methods = {"Prominent cells (experimental)", "Cellpose baseline", "Cellpose + DTECMA (without classifier)"};
                dialog.addChoice("Method", methods, methods[settings.detectionPipeline.equals("prominent") ? 0 : 1]);
                dialog.addMessage("Uses the current image. No foreground mask is required.");
                dialog.showDialog();
                if (dialog.wasCanceled()) return;
                pipeline = new String[] {"prominent", "cellpose", "unfiltered"}[dialog.getNextChoiceIndex()];
            }
            Path runs = settings.projectDirectory.resolve("analysis_runs");
            Files.createDirectories(runs);
            Path run = Files.createTempDirectory(runs, "cells-");
            Path imagePath = run.resolve("input.tif");
            // Snapshot the full active pixel plane, including unsaved crops/edits.
            // Processor duplication avoids accidentally cropping to an active ROI.
            saveImageSnapshot(image, imagePath);
            Path output = run.resolve("predictions.json");

            IJ.showStatus("Detecting cells in " + image.getTitle() + "...");
            IJ.log("Cell detection method: " + pipeline + "; results: " + run);
            String predictionOutput = runPrediction(imagePath, output, pipeline);
            if (!predictionOutput.isEmpty()) {
                IJ.log("Cellpose output:\n" + predictionOutput);
            }

            PredictionFile predictionFile = JsonLoader.load(output.toString());
            List<PolygonRoi> rois = RoiCreator.createRois(predictionFile.predictions);

            if (rois.isEmpty()) {
                IJ.showMessage("Run AI Detection", "No cells passed detection. Diagnostics: " + run);
                return;
            }

            RoiManager roiManager = RoiManager.getInstance();
            if (roiManager == null) {
                roiManager = new RoiManager();
            }

            for (PolygonRoi roi : rois) {
                roiManager.addRoi(roi);
            }

            roiManager.setVisible(true);
            roiManager.runCommand(image, "Show All");
            image.updateAndDraw();
            IJ.showStatus("Cellpose finished: " + rois.size() + " ROIs added.");

            IJ.showMessage(
                    "Run AI Detection",
                    "Added " + rois.size() + " cell ROIs.\nResults: " + run
            );
        } catch (Exception e) {
            String message = e.getMessage() == null ? e.toString() : e.getMessage();
            IJ.showMessage("Run AI Detection Error", message);
            IJ.log(e.toString());
        }
    }

    static void saveImageSnapshot(ImagePlus image, Path path) throws Exception {
        ImagePlus snapshot = new ImagePlus("Detection input", image.getProcessor().duplicate());
        if (!new FileSaver(snapshot).saveAsTiff(path.toString())) {
            throw new Exception("Could not save the current image for detection.");
        }
    }

    private void validateAiFiles() throws Exception {
        if (!Files.isExecutable(settings.pythonPath)) {
            throw new Exception("Python environment was not found: " + settings.pythonPath);
        }
        if (!Files.isRegularFile(settings.predictScript)) {
            throw new Exception("Prediction script was not found: " + settings.predictScript);
        }
    }

    private void ensureSettings() throws Exception {
        if (settings != null) return;
        try {
            settings = ProjectSettings.load();
        } catch (IllegalStateException automaticDetectionError) {
            DirectoryChooser chooser = new DirectoryChooser("Select Cellpose project folder");
            String selected = chooser.getDirectory();
            if (selected == null) {
                throw automaticDetectionError;
            }
            settings = ProjectSettings.fromProject(Paths.get(selected));
        }
    }

    private String runPrediction(Path imagePath, Path outputPath, String pipeline) throws Exception {
        List<String> command = new ArrayList<String>();
        java.util.Collections.addAll(command,
                settings.pythonPath.toString(),
                settings.predictScript.toString(),
                imagePath.toString(),
                outputPath.toString(),
                "--model",
                settings.cellposeModel,
                "--gpu",
                "--pipeline",
                pipeline
        );
        ProcessBuilder processBuilder = new ProcessBuilder(command);
        processBuilder.directory(new File(settings.projectDirectory.toString()));
        processBuilder.redirectErrorStream(true);

        // Request NVIDIA PRIME offload when ImageJ itself is running on the
        // integrated GPU. This is the same setup used to launch Blender on
        // this hybrid-graphics laptop.
        Map<String, String> environment = processBuilder.environment();
        environment.put("__NV_PRIME_RENDER_OFFLOAD", "1");
        environment.put("__GLX_VENDOR_LIBRARY_NAME", "nvidia");

        Process process = processBuilder.start();
        StringBuilder output = new StringBuilder();

        Thread outputReader = new Thread(new Runnable() {
            @Override
            public void run() {
                try (BufferedReader reader = new BufferedReader(
                        new InputStreamReader(process.getInputStream()))) {
                    String line;
                    while ((line = reader.readLine()) != null) {
                        output.append(line).append(System.lineSeparator());
                        IJ.log("Cellpose: " + line);
                    }
                } catch (Exception e) {
                    output.append("Unable to read Cellpose output: ")
                            .append(e.getMessage())
                            .append(System.lineSeparator());
                }
            }
        }, "cellpose-output-reader");
        outputReader.start();

        boolean finished = process.waitFor(PREDICTION_TIMEOUT_MINUTES, TimeUnit.MINUTES);
        if (!finished) {
            process.destroyForcibly();
            outputReader.join();
            throw new Exception(
                    "Cellpose did not finish within " + PREDICTION_TIMEOUT_MINUTES
                    + " minutes.\n" + output.toString().trim()
            );
        }

        outputReader.join();
        if (process.exitValue() != 0) {
            throw new Exception(
                    "Cellpose exited with code " + process.exitValue()
                    + ".\n" + output.toString().trim()
            );
        }
        if (!Files.isRegularFile(outputPath)) {
            throw new Exception("Cellpose finished without creating " + outputPath);
        }

        return output.toString().trim();
    }
}
