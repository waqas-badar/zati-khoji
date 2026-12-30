package com.zatikhoji.ui;

import com.zatikhoji.core.config.AppStateStore;
import com.zatikhoji.core.config.UserSettings;
import javafx.collections.FXCollections;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.control.Alert;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.Separator;
import javafx.scene.control.Spinner;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.stage.Modality;
import javafx.stage.Stage;
import javafx.stage.Window;

import java.io.IOException;
import java.net.URL;
import java.util.function.Consumer;

/**
 * User-friendly Settings dialog for Hardware Acceleration, CPU Usage, Search Relevance,
 * Office/Image Size Limits, and optional startup update checks.
 */
public class SettingsDialog {

    private final Stage stage = new Stage();
    private final AppStateStore stateStore;
    private final Consumer<UserSettings> onSaved;

    private final ComboBox<UserSettings.ExecutionMode> executionModeCombo = new ComboBox<>();
    private final ComboBox<UserSettings.CpuUsageProfile> cpuProfileCombo = new ComboBox<>();
    private final ComboBox<UserSettings.RelevanceStrictness> relevanceCombo = new ComboBox<>();
    private final Spinner<Integer> maxResultsSpinner = new Spinner<>(10, 100, UserSettings.DEFAULT_MAX_SEARCH_RESULTS, 5);
    private final Spinner<Integer> imageCapSpinner = new Spinner<>(10, 500, UserSettings.DEFAULT_MAX_IMAGE_MB, 10);
    private final Spinner<Integer> wordCapSpinner = new Spinner<>(10, 1024, UserSettings.DEFAULT_MAX_WORD_MB, 25);
    private final Spinner<Integer> pptCapSpinner = new Spinner<>(10, 2048, UserSettings.DEFAULT_MAX_PRESENTATION_MB, 25);
    private final CheckBox checkUpdatesBox = new CheckBox(
            "Check for updates on startup (optional \u2014 connects to GitHub)");

    public SettingsDialog(
            Window owner,
            AppStateStore stateStore,
            String activeProvider,
            Consumer<UserSettings> onSaved
    ) {
        this.stateStore = stateStore;
        this.onSaved = onSaved;

        stage.setTitle("Zati-Khoji \u2014 Settings");
        stage.initModality(Modality.APPLICATION_MODAL);
        if (owner != null) {
            stage.initOwner(owner);
        }

        UserSettings current = stateStore.loadSettings();

        executionModeCombo.setItems(FXCollections.observableArrayList(UserSettings.ExecutionMode.values()));
        executionModeCombo.setMaxWidth(Double.MAX_VALUE);

        cpuProfileCombo.setItems(FXCollections.observableArrayList(UserSettings.CpuUsageProfile.values()));
        cpuProfileCombo.setMaxWidth(Double.MAX_VALUE);

        relevanceCombo.setItems(FXCollections.observableArrayList(UserSettings.RelevanceStrictness.values()));
        relevanceCombo.setMaxWidth(Double.MAX_VALUE);

        maxResultsSpinner.setEditable(true);
        maxResultsSpinner.setPrefWidth(110);
        imageCapSpinner.setEditable(true);
        wordCapSpinner.setEditable(true);
        pptCapSpinner.setEditable(true);
        imageCapSpinner.setPrefWidth(110);
        wordCapSpinner.setPrefWidth(110);
        pptCapSpinner.setPrefWidth(110);

        applyToControls(current);

        Label header = new Label("Settings");
        header.getStyleClass().add("result-title");

        // Section 1: Performance & Hardware
        Label perfHeader = new Label("Performance & Hardware Acceleration");
        perfHeader.getStyleClass().add("section-title");

        String providerText = (activeProvider != null && !activeProvider.isBlank()) ? activeProvider : "CPU";
        Label providerInfo = new Label("Active engine provider: " + providerText
                + " (Auto falls back to CPU safely on laptops without a compatible GPU).");
        providerInfo.getStyleClass().add("result-path");
        providerInfo.setWrapText(true);
        providerInfo.setMinHeight(Region.USE_PREF_SIZE);

        Label execLabel = new Label("Hardware Acceleration:");
        Label cpuLabel = new Label("CPU Usage During Indexing:");

        // Section 2: Search Relevance & Results
        Label searchHeader = new Label("Search Relevance & Results");
        searchHeader.getStyleClass().add("section-title");

        Label relevanceHint = new Label(
                "Controls how strictly semantic search filters out loosely related matches.");
        relevanceHint.getStyleClass().add("result-path");
        relevanceHint.setWrapText(true);
        relevanceHint.setMinHeight(Region.USE_PREF_SIZE);

        HBox maxResultsRow = new HBox(10, new Label("Max files shown per search:"), maxResultsSpinner);
        maxResultsRow.setAlignment(Pos.CENTER_LEFT);

        // Section 3: File Size Limits
        Label limitsHeader = new Label("File Size Limits (Memory Safety)");
        limitsHeader.getStyleClass().add("section-title");

        Label limitsHint = new Label(
                "PDF, plain text, Markdown, web, e-books, audio, and video stream in constant RAM with no size cap. "
                        + "Office (POI) and standalone image files use the limits below:");
        limitsHint.getStyleClass().add("result-path");
        limitsHint.setWrapText(true);
        limitsHint.setMinHeight(Region.USE_PREF_SIZE);

        GridPane limitsGrid = new GridPane();
        limitsGrid.setHgap(12);
        limitsGrid.setVgap(8);
        limitsGrid.add(new Label("Images (.jpg, .png, .tiff, .webp):"), 0, 0);
        limitsGrid.add(imageCapSpinner, 1, 0);
        limitsGrid.add(new Label("MB"), 2, 0);

        limitsGrid.add(new Label("Word & Outlook (.docx, .doc, .msg):"), 0, 1);
        limitsGrid.add(wordCapSpinner, 1, 1);
        limitsGrid.add(new Label("MB"), 2, 1);

        limitsGrid.add(new Label("PowerPoint (.pptx, .ppt):"), 0, 2);
        limitsGrid.add(pptCapSpinner, 1, 2);
        limitsGrid.add(new Label("MB"), 2, 2);

        // Section 4: Privacy & Updates
        Label updatesHeader = new Label("Privacy & Updates");
        updatesHeader.getStyleClass().add("section-title");

        // Footer buttons
        Button resetButton = new Button("Reset Defaults");
        resetButton.getStyleClass().add("secondary-button");
        resetButton.setOnAction(e -> applyToControls(UserSettings.defaults()));

        Button cancelButton = new Button("Cancel");
        cancelButton.getStyleClass().add("secondary-button");
        cancelButton.setOnAction(e -> stage.close());

        Button saveButton = new Button("Save");
        saveButton.getStyleClass().add("accent-button");
        saveButton.setOnAction(e -> handleSave());

        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);
        HBox footer = new HBox(8, resetButton, spacer, cancelButton, saveButton);
        footer.setAlignment(Pos.CENTER_LEFT);

        VBox content = new VBox(
                10,
                header,
                new Separator(),
                perfHeader,
                execLabel,
                executionModeCombo,
                providerInfo,
                cpuLabel,
                cpuProfileCombo,
                new Separator(),
                searchHeader,
                relevanceCombo,
                relevanceHint,
                maxResultsRow,
                new Separator(),
                limitsHeader,
                limitsHint,
                limitsGrid,
                new Separator(),
                updatesHeader,
                checkUpdatesBox,
                new Separator(),
                footer
        );
        content.setPadding(new Insets(18));
        content.setPrefWidth(540);

        ScrollPane scrollPane = new ScrollPane(content);
        scrollPane.setFitToWidth(true);
        scrollPane.setHbarPolicy(ScrollPane.ScrollBarPolicy.NEVER);
        scrollPane.setStyle("-fx-background-color: transparent; -fx-background: #f7f5f0;");

        Scene scene = new Scene(scrollPane, 560, 600);
        URL stylesheet = SettingsDialog.class.getResource("/com/zatikhoji/ui/styles.css");
        if (stylesheet != null) {
            scene.getStylesheets().add(stylesheet.toExternalForm());
        }
        stage.setScene(scene);
    }

    public void show() {
        stage.show();
    }

    private void applyToControls(UserSettings settings) {
        executionModeCombo.setValue(settings.executionMode());
        cpuProfileCombo.setValue(settings.cpuUsageProfile());
        relevanceCombo.setValue(settings.relevanceStrictness());
        maxResultsSpinner.getValueFactory().setValue(settings.maxSearchResults());
        imageCapSpinner.getValueFactory().setValue(settings.maxImageSizeMb());
        wordCapSpinner.getValueFactory().setValue(settings.maxWordSizeMb());
        pptCapSpinner.getValueFactory().setValue(settings.maxPresentationSizeMb());
        checkUpdatesBox.setSelected(settings.checkUpdatesOnStartup());
    }

    private void handleSave() {
        UserSettings updated = new UserSettings(
                executionModeCombo.getValue(),
                cpuProfileCombo.getValue(),
                relevanceCombo.getValue(),
                imageCapSpinner.getValue(),
                wordCapSpinner.getValue(),
                pptCapSpinner.getValue(),
                checkUpdatesBox.isSelected(),
                maxResultsSpinner.getValue()
        );
        try {
            stateStore.saveSettings(updated);
            if (onSaved != null) {
                onSaved.accept(updated);
            }
            stage.close();
        } catch (IOException e) {
            Alert alert = new Alert(Alert.AlertType.ERROR);
            alert.setTitle("Settings Error");
            alert.setHeaderText("Could not save settings");
            alert.setContentText(e.getMessage());
            alert.initOwner(stage);
            alert.showAndWait();
        }
    }
}
