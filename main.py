import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DIP Midterm - Image Processing App")
        self.image = None       # orijinal
        self.processed = None   # işlenmiş

        # --- Görüntü panelleri ---
        self.orig_label = QLabel("Original")
        self.res_label = QLabel("Result")
        self.orig_label.setAlignment(Qt.AlignCenter)
        self.res_label.setAlignment(Qt.AlignCenter)

        img_row = QHBoxLayout()
        img_row.addWidget(self.orig_label)
        img_row.addWidget(self.res_label)

        # --- Dosya butonları ---
        btn_open = QPushButton("Open Image")
        btn_save = QPushButton("Save Result")
        btn_reset = QPushButton("Reset")

        btn_open.clicked.connect(self.open_image)
        btn_save.clicked.connect(self.save_image)
        btn_reset.clicked.connect(self.reset_image)

        file_row = QHBoxLayout()
        file_row.addWidget(btn_open)
        file_row.addWidget(btn_save)
        file_row.addWidget(btn_reset)


        ########   BASIC OPERATIONS

        basic_box = QGroupBox("Basic Operations")
        basic_layout = QHBoxLayout()

        btn_gray = QPushButton("Grayscale")
        btn_flip_h = QPushButton("Flip Horizontal")
        btn_flip_v = QPushButton("Flip Vertical")
        btn_rot90 = QPushButton("Rotate 90° CW")
        btn_rotm90 = QPushButton("Rotate 90° CCW")

        btn_gray.clicked.connect(self.to_gray)
        btn_flip_h.clicked.connect(self.flip_horizontal)
        btn_flip_v.clicked.connect(self.flip_vertical)
        btn_rot90.clicked.connect(self.rotate_90_cw)
        btn_rotm90.clicked.connect(self.rotate_90_ccw)

        for b in [btn_gray, btn_flip_h, btn_flip_v, btn_rot90, btn_rotm90]:
            basic_layout.addWidget(b)

        basic_box.setLayout(basic_layout)


        ########   AFFINE TRANSFORMS

        affine_box = QGroupBox("Affine Transforms")
        affine_layout = QHBoxLayout()

        btn_rot_free = QPushButton("Rotate (angle)")
        btn_scale = QPushButton("Scale (sx, sy)")
        btn_translate = QPushButton("Translate (dx, dy)")
        btn_shear_x = QPushButton("Shear X")
        btn_shear_y = QPushButton("Shear Y")
        btn_shear_xy = QPushButton("Shear X+Y")

        btn_rot_free.clicked.connect(self.rotate_free)
        btn_scale.clicked.connect(self.scale_image)
        btn_translate.clicked.connect(self.translate_image)
        btn_shear_x.clicked.connect(self.shear_x)
        btn_shear_y.clicked.connect(self.shear_y)
        btn_shear_xy.clicked.connect(self.shear_xy)

        for b in [btn_rot_free, btn_scale, btn_translate,
                  btn_shear_x, btn_shear_y, btn_shear_xy]:
            affine_layout.addWidget(b)

        affine_box.setLayout(affine_layout)


        ########   INTENSITY

        intensity_box = QGroupBox("Intensity Transformations")
        intensity_layout = QHBoxLayout()

        # Negatif ve contrast stretch butonları
        btn_negative = QPushButton("Negative")
        btn_contrast = QPushButton("Contrast Stretch")

        btn_negative.clicked.connect(self.negative)
        btn_contrast.clicked.connect(self.contrast_stretch)

        intensity_layout.addWidget(btn_negative)
        intensity_layout.addWidget(btn_contrast)

        # Gamma slider + label + buton
        self.gamma_label = QLabel("Gamma: 1.00")

        self.gamma_slider = QSlider(Qt.Horizontal)
        self.gamma_slider.setRange(10, 300)  # 0.10 – 3.00 arası
        self.gamma_slider.setValue(100)  # başlangıç: 1.00
        self.gamma_slider.valueChanged.connect(self.on_gamma_slider_changed)

        btn_gamma = QPushButton("Apply Gamma")
        btn_gamma.clicked.connect(self.gamma_correction)

        intensity_layout.addWidget(self.gamma_label)
        intensity_layout.addWidget(self.gamma_slider)
        intensity_layout.addWidget(btn_gamma)

        intensity_box.setLayout(intensity_layout)


        ########   SPATIAL FILTERS

        filter_box = QGroupBox("Spatial Filters")
        filter_layout = QHBoxLayout()

        btn_mean = QPushButton("Mean")
        btn_gauss = QPushButton("Gaussian")
        btn_median = QPushButton("Median")
        btn_lapl = QPushButton("Laplacian")
        btn_sobelx = QPushButton("Sobel X")
        btn_sobely = QPushButton("Sobel Y")

        btn_mean.clicked.connect(self.filter_mean)
        btn_gauss.clicked.connect(self.filter_gaussian)
        btn_median.clicked.connect(self.filter_median)
        btn_lapl.clicked.connect(self.filter_laplacian)
        btn_sobelx.clicked.connect(self.filter_sobel_x)
        btn_sobely.clicked.connect(self.filter_sobel_y)

        for b in [btn_mean, btn_gauss, btn_median, btn_lapl, btn_sobelx, btn_sobely]:
            filter_layout.addWidget(b)

        filter_box.setLayout(filter_layout)


        ########   HISTOGRAM

        hist_box = QGroupBox("Histogram Operations")
        hist_layout = QHBoxLayout()

        btn_show_hist = QPushButton("Show Histogram")
        btn_eq_hist = QPushButton("Histogram Equalization")

        btn_show_hist.clicked.connect(self.show_histogram)
        btn_eq_hist.clicked.connect(self.equalize_histogram)

        hist_layout.addWidget(btn_show_hist)
        hist_layout.addWidget(btn_eq_hist)
        hist_box.setLayout(hist_layout)


        #########   MORPHOLOGY

        morph_box = QGroupBox("Morphological Operations")
        morph_layout = QHBoxLayout()

        btn_thresh_otsu = QPushButton("Otsu Threshold")
        btn_erode = QPushButton("Erode")
        btn_dilate = QPushButton("Dilate")
        btn_open_m = QPushButton("Open")
        btn_close_m = QPushButton("Close")

        btn_thresh_otsu.clicked.connect(self.otsu_threshold)
        btn_erode.clicked.connect(self.morph_erode)
        btn_dilate.clicked.connect(self.morph_dilate)
        btn_open_m.clicked.connect(self.morph_open)
        btn_close_m.clicked.connect(self.morph_close)

        for b in [btn_thresh_otsu, btn_erode, btn_dilate, btn_open_m, btn_close_m]:
            morph_layout.addWidget(b)

        morph_box.setLayout(morph_layout)

        # --- Ana layout ---
        main_layout = QVBoxLayout()
        main_layout.addLayout(img_row)
        main_layout.addLayout(file_row)
        main_layout.addWidget(basic_box)
        main_layout.addWidget(affine_box)
        main_layout.addWidget(intensity_box)
        main_layout.addWidget(filter_box)
        main_layout.addWidget(hist_box)
        main_layout.addWidget(morph_box)

        self.setLayout(main_layout)
        self.resize(1300, 800)


    ########   DOSYA & GÖRÜNTÜ GÖSTERME

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image")
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.critical(self, "Error",
                                 "Image cannot be opened.\nMove it out of OneDrive or rename it.")
            return
        self.image = img
        self.processed = img.copy()
        self.show_images()

    def save_image(self):
        if self.processed is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Result",
            "",
            "PNG Images (*.png);;JPEG Images (*.jpg *.jpeg);;BMP Images (*.bmp);;All Files (*)"
        )

        if not path:
            return

        root, ext = os.path.splitext(path)
        if ext == "":
            path = root + ".png"

        rgb = cv2.cvtColor(self.processed, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w

        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        ok = qimg.save(path)
        if not ok:
            QMessageBox.warning(self, "Save Error", "Image could not be saved!")

    def reset_image(self):
        if self.image is not None:
            self.processed = self.image.copy()
            self.show_images()

    def show_images(self):
        if self.image is not None:
            self.orig_label.setPixmap(self.to_pixmap(self.image))
        if self.processed is not None:
            self.res_label.setPixmap(self.to_pixmap(self.processed))

    def to_pixmap(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg).scaled(
            600, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )


    #########   BASIC OPERATIONS

    def to_gray(self):
        if self.processed is None:
            return
        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        self.processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def flip_horizontal(self):
        if self.processed is None:
            return
        self.processed = cv2.flip(self.processed, 1)
        self.show_images()

    def flip_vertical(self):
        if self.processed is None:
            return
        self.processed = cv2.flip(self.processed, 0)
        self.show_images()

    def rotate_90_cw(self):
        if self.processed is None:
            return
        self.processed = cv2.rotate(self.processed, cv2.ROTATE_90_CLOCKWISE)
        self.show_images()

    def rotate_90_ccw(self):
        if self.processed is None:
            return
        self.processed = cv2.rotate(self.processed, cv2.ROTATE_90_COUNTERCLOCKWISE)
        self.show_images()


    #########   AFFINE TRANSFORMS

    def rotate_free(self):
        if self.processed is None:
            return
        angle, ok = QInputDialog.getDouble(
            self, "Rotate", "Angle (degrees, +CCW):", 0.0, -360.0, 360.0, 1
        )
        if not ok:
            return
        h, w = self.processed.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        self.processed = cv2.warpAffine(
            self.processed, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )
        self.show_images()

    def scale_image(self):
        if self.processed is None:
            return
        sx, ok1 = QInputDialog.getDouble(
            self, "Scale", "Scale X (sx):", 1.0, 0.1, 5.0, 2
        )
        if not ok1:
            return
        sy, ok2 = QInputDialog.getDouble(
            self, "Scale", "Scale Y (sy):", 1.0, 0.1, 5.0, 2
        )
        if not ok2:
            return
        h, w = self.processed.shape[:2]
        new_w = int(w * sx)
        new_h = int(h * sy)
        self.processed = cv2.resize(self.processed, (new_w, new_h),
                                    interpolation=cv2.INTER_LINEAR)
        self.show_images()

    def translate_image(self):
        if self.processed is None:
            return
        dx, ok1 = QInputDialog.getInt(self, "Translate", "dx (pixels, +right):", 0, -5000, 5000)
        if not ok1:
            return
        dy, ok2 = QInputDialog.getInt(self, "Translate", "dy (pixels, +down):", 0, -5000, 5000)
        if not ok2:
            return
        h, w = self.processed.shape[:2]
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        self.processed = cv2.warpAffine(
            self.processed, M, (w, h),
            borderMode=cv2.BORDER_REFLECT
        )
        self.show_images()

    def shear_x(self):
        if self.processed is None:
            return
        kx, ok = QInputDialog.getDouble(self, "Shear X", "Shear factor kx:", 0.2, -5.0, 5.0, 2)
        if not ok:
            return
        h, w = self.processed.shape[:2]
        M = np.float32([[1, kx, 0],
                        [0, 1, 0]])
        self.processed = cv2.warpAffine(
            self.processed, M, (w, h),
            borderMode=cv2.BORDER_REFLECT
        )
        self.show_images()

    def shear_y(self):
        if self.processed is None:
            return
        ky, ok = QInputDialog.getDouble(self, "Shear Y", "Shear factor ky:", 0.2, -5.0, 5.0, 2)
        if not ok:
            return
        h, w = self.processed.shape[:2]
        M = np.float32([[1, 0, 0],
                        [ky, 1, 0]])
        self.processed = cv2.warpAffine(
            self.processed, M, (w, h),
            borderMode=cv2.BORDER_REFLECT
        )
        self.show_images()

    def shear_xy(self):
        if self.processed is None:
            return
        kx, ok1 = QInputDialog.getDouble(self, "Shear X+Y", "Shear factor kx:", 0.2, -5.0, 5.0, 2)
        if not ok1:
            return
        ky, ok2 = QInputDialog.getDouble(self, "Shear X+Y", "Shear factor ky:", 0.2, -5.0, 5.0, 2)
        if not ok2:
            return
        h, w = self.processed.shape[:2]
        M = np.float32([[1, kx, 0],
                        [ky, 1, 0]])
        self.processed = cv2.warpAffine(
            self.processed, M, (w, h),
            borderMode=cv2.BORDER_REFLECT
        )
        self.show_images()


    #########   INTENSITY TRANSFORMS

    def negative(self):
        if self.processed is None:
            return
        self.processed = 255 - self.processed
        self.show_images()

    def contrast_stretch(self):
        if self.processed is None:
            return
        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        min_val = np.min(gray)
        max_val = np.max(gray)
        if max_val == min_val:
            return
        stretched = (gray - min_val) * 255.0 / (max_val - min_val)
        stretched = np.clip(stretched, 0, 255).astype(np.uint8)
        self.processed = cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def on_gamma_slider_changed(self, value):
        """Slider hareket edince label güncellenir."""
        gamma = value / 100.0
        if hasattr(self, "gamma_label") and self.gamma_label is not None:
            self.gamma_label.setText(f"Gamma: {gamma:.2f}")

    def gamma_correction(self):
        """Gamma Correction: slider değerini kullanarak uygular."""
        if self.processed is None:
            return

        # Slider 10–300 arası → gerçek gamma = slider / 100
        if hasattr(self, "gamma_slider") and self.gamma_slider is not None:
            gamma = self.gamma_slider.value() / 100.0
        else:
            gamma = 1.0  # güvenlik, normalde buraya düşmez

        img = self.processed.astype(np.float32) / 255.0
        img = np.power(img, gamma)
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        self.processed = img
        self.show_images()


    #########   SPATIAL FILTERS


    def get_kernel_size(self, title="Kernel Size"):
        dialog = QInputDialog(self)
        dialog.setWindowTitle(title)
        dialog.setLabelText("Kernel size (odd number):")
        dialog.setInputMode(QInputDialog.IntInput)
        dialog.setIntRange(1, 25)
        dialog.setIntValue(3)

        #  Spinbox’u bulup step değerini 2 yapıyoruz
        spin = dialog.findChild(QSpinBox)
        if spin:
            spin.setSingleStep(2)

        if dialog.exec_() != QDialog.Accepted:
            return None  # kullanıcı Cancel'a basmış

        k = dialog.intValue()

        # Güvenlik: çift sayı girilmişse filtre uygulanmasın
        if k % 2 == 0:
            QMessageBox.warning(self, "Invalid Kernel",
                                "Kernel size must be an odd number!")
            return None

        return k

    def filter_mean(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Mean Filter")
        if k is None:
            return

        self.processed = cv2.blur(self.processed, (k, k))
        self.show_images()

    def filter_gaussian(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Gaussian Blur")
        if k is None:
            return

        self.processed = cv2.GaussianBlur(self.processed, (k, k), 0)
        self.show_images()

    def filter_median(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Median Filter")
        if k is None:
            return

        self.processed = cv2.medianBlur(self.processed, k)
        self.show_images()

    def filter_laplacian(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Laplacian Kernel")
        if k is None:
            return

        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (k, k), 0)

        lap = cv2.Laplacian(blur, cv2.CV_64F, ksize=k)
        lap = cv2.convertScaleAbs(lap)

        self.processed = cv2.cvtColor(lap, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def filter_sobel_x(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Sobel X Kernel")
        if k is None:
            return

        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (k, k), 0)

        sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=k)
        sobelx = cv2.convertScaleAbs(sobelx)

        self.processed = cv2.cvtColor(sobelx, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def filter_sobel_y(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Sobel Y Kernel")
        if k is None:
            return

        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (k, k), 0)

        sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=k)
        sobely = cv2.convertScaleAbs(sobely)

        self.processed = cv2.cvtColor(sobely, cv2.COLOR_GRAY2BGR)
        self.show_images()


    #########   HISTOGRAM

    def show_histogram(self):
        if self.processed is None:
            return

        # 1) Griye çevir
        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)

        # 2) Histogram hesabı (256 bin, 0–256 aralığı)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

        # 3) Normalize et (0–255 arası)
        hist = cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)

        # 4) Histogramı çizeceğimiz boş beyaz görüntü
        h, w = 300, 256
        hist_img = np.full((h, w, 3), 255, dtype=np.uint8)

        # 5) Her intensite için dikey çizgi
        for x in range(256):
            val = int(hist[x][0])
            cv2.line(hist_img, (x, h - 1), (x, h - 1 - val), (0, 0, 0), 1)

        # 6) Bunu küçük bir PyQt penceresinde göster
        rgb = cv2.cvtColor(hist_img, cv2.COLOR_BGR2RGB)
        hh, ww, ch = rgb.shape
        bytes_per_line = ch * ww
        qimg = QImage(rgb.data, ww, hh, bytes_per_line, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        dlg = QDialog(self)
        dlg.setWindowTitle("Histogram")
        lbl = QLabel()
        lbl.setPixmap(pix)
        layout = QVBoxLayout()
        layout.addWidget(lbl)
        dlg.setLayout(layout)
        dlg.exec_()

    def equalize_histogram(self):
        if self.processed is None:
            return
        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)
        self.processed = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
        self.show_images()


    #########   MORPHOLOGY

    def _get_binary(self):
        """Mevcut görüntüden ikili (binary) maske üretir (Otsu)."""
        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th

    def otsu_threshold(self):
        if self.processed is None:
            return
        th = self._get_binary()
        self.processed = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def morph_erode(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Erode Kernel")
        if k is None:
            return

        th = self._get_binary()
        kernel = np.ones((k, k), np.uint8)
        eroded = cv2.erode(th, kernel, iterations=1)
        self.processed = cv2.cvtColor(eroded, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def morph_dilate(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Dilate Kernel")
        if k is None:
            return

        th = self._get_binary()
        kernel = np.ones((k, k), np.uint8)
        dilated = cv2.dilate(th, kernel, iterations=1)
        self.processed = cv2.cvtColor(dilated, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def morph_open(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Open Kernel")
        if k is None:
            return

        th = self._get_binary()
        kernel = np.ones((k, k), np.uint8)
        opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
        self.processed = cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR)
        self.show_images()

    def morph_close(self):
        if self.processed is None:
            return

        k = self.get_kernel_size("Close Kernel")
        if k is None:
            return

        th = self._get_binary()
        kernel = np.ones((k, k), np.uint8)
        closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
        self.processed = cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)
        self.show_images()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
