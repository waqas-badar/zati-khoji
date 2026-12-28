package com.zatikhoji;

import com.zatikhoji.core.config.AppStateStore;
import com.zatikhoji.ui.MainView;
import javafx.application.Application;
import javafx.scene.Scene;
import javafx.scene.image.Image;
import javafx.stage.Stage;

import java.io.InputStream;
import java.net.URL;

/**
 * Entry point for the Zati Khoji desktop application.
 */
public class MainApp extends Application {

    private static final String APP_TITLE = "Zati Khoji \u2014 Personal Detective";
    private static final double DEFAULT_WIDTH = 1024;
    private static final double DEFAULT_HEIGHT = 680;
    private static final double MIN_WIDTH = 760;
    private static final double MIN_HEIGHT = 500;

    private MainView mainView;

    @Override
    public void start(Stage primaryStage) {
        AppStateStore stateStore = new AppStateStore();
        this.mainView = new MainView(stateStore);

        Scene scene = new Scene(mainView, DEFAULT_WIDTH, DEFAULT_HEIGHT);
        URL stylesheet = MainApp.class.getResource("/com/zatikhoji/ui/styles.css");
        if (stylesheet != null) {
            scene.getStylesheets().add(stylesheet.toExternalForm());
        }

        primaryStage.setTitle(APP_TITLE);
        try (InputStream iconStream = MainApp.class.getResourceAsStream("/com/zatikhoji/ui/app-icon.png")) {
            if (iconStream != null) {
                primaryStage.getIcons().add(new Image(iconStream));
            }
        } catch (Exception ignored) {
        }
        primaryStage.setMinWidth(MIN_WIDTH);
        primaryStage.setMinHeight(MIN_HEIGHT);
        primaryStage.setScene(scene);
        primaryStage.show();

        mainView.initializeAsync();
    }

    @Override
    public void stop() {
        if (mainView != null) {
            mainView.shutdown();
        }
    }

    public static void main(String[] args) {
        launch(args);
    }
}
