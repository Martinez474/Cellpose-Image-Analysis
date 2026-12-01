import ij.ImagePlus;
import ij.gui.PolygonRoi;
import ij.gui.Roi;
import ij.io.Opener;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/** Headless integration check of snapshot -> Python image-only pipeline -> ROI importer. */
public class PluginImageOnlySmoke {
    public static void main(String[] args) throws Exception {
        Path project = Paths.get(args[0]).toAbsolutePath();
        ij.plugin.PlugIn isolated = Run_Prominent_Cells.newDetector(project);
        if (isolated.getClass().getClassLoader() == Run_AI_Detection.class.getClassLoader()) {
            throw new Exception("Detector did not isolate the previously loaded plugin classes");
        }
        ((java.net.URLClassLoader) isolated.getClass().getClassLoader()).close();
        ImagePlus image = new Opener().openImage(args[1]);
        if (image == null) throw new Exception("Could not open input image");
        Path output = Paths.get(args[2]).toAbsolutePath();
        Files.createDirectories(output);
        Path snapshot = output.resolve("input.tif");
        image.setRoi(new Roi(2, 3, 7, 8));
        Run_AI_Detection.saveImageSnapshot(image, snapshot);
        ImagePlus saved = new Opener().openImage(snapshot.toString());
        if (saved.getWidth() != image.getWidth() || saved.getHeight() != image.getHeight()) {
            throw new Exception("Snapshot was incorrectly cropped to the selection");
        }
        for (int y = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                if (saved.getProcessor().getPixel(x, y) != image.getProcessor().getPixel(x, y)) {
                    throw new Exception("Snapshot changed input pixels");
                }
            }
        }
        Field settings = Run_AI_Detection.class.getDeclaredField("settings");
        settings.setAccessible(true);
        settings.set(null, ProjectSettings.fromProject(project));
        Method prediction = Run_AI_Detection.class.getDeclaredMethod("runPrediction", Path.class, Path.class, String.class);
        prediction.setAccessible(true);
        Path json = output.resolve("predictions.json");
        prediction.invoke(new Run_AI_Detection(), snapshot, json, args.length > 3 ? args[3] : "prominent");
        PredictionFile payload = JsonLoader.load(json.toString());
        List<PolygonRoi> rois = RoiCreator.createRois(payload.predictions);
        if (rois.isEmpty()) throw new Exception("Image-only pipeline returned no valid ROIs");
        if (rois.size() != payload.predictions.size()) throw new Exception("ROI importer lost predictions");
        for (PolygonRoi roi : rois) {
            java.awt.Rectangle bounds = roi.getBounds();
            if (bounds.x < 0 || bounds.y < 0 || bounds.x+bounds.width > image.getWidth()
                    || bounds.y+bounds.height > image.getHeight()) {
                throw new Exception("Prediction coordinates do not match snapshot dimensions");
            }
        }
        System.out.println("PASS: full current-image snapshot, no mask input, " + rois.size() + " valid ROIs");
    }
}
