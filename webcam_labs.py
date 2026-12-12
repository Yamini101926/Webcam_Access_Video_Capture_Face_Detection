#!/usr/bin/env python3
"""Webcam CV Lab Suite - Labs 1-7 + Integrated Practical in ONE switchable window.
Install: py -m pip install "opencv-python<5" numpy
Run:     py Webcam_Labs_short.py [--source 0 | photo.jpg | photo_folder | clip.mp4]  (falls back to ./input photos)
Labs:    1 Live  2 Capture  3 Grayscale  4 Blur  5 Face detection  6 Resolution/FPS  7 Record  8 Integrated
Keys:    C photo  K kernel  P detector preset  R resolution  V record 10 s  N next photo  Q/ESC quit
Face detection only finds face-like regions; it does NOT identify anyone."""
import argparse, sys, time                             # argparse = command-line options, sys = exit, time = FPS / timers
from pathlib import Path                               # Path = easy file and folder paths
import cv2, numpy as np                                # cv2 = OpenCV (camera + image processing), numpy = image arrays

OUT, INP = Path(__file__).resolve().parent / "output", Path(__file__).resolve().parent / "input"   # Saved files / fallback photos
IMG, VID = (".jpg", ".jpeg", ".png", ".bmp", ".webp"), (".mp4", ".avi", ".mov", ".mkv")             # Accepted file types
FONT, GREEN, YELLOW, RED, WHITE = cv2.FONT_HERSHEY_SIMPLEX, (0, 255, 0), (0, 255, 255), (60, 60, 255), (255, 255, 255)  # Font + BGR colours
KERNELS, RES = (3, 5, 9), ((640, 480), (1280, 720))    # Lab 4 blur kernel sizes / Lab 6 resolutions to compare
PRESETS = ((1.05, 8), (1.05, 3), (1.1, 5), (1.05, 5))  # Lab 5: (scaleFactor, minNeighbors) settings to try
LABS = {1: ("Lab 1: Live video", "Move an object in front of the camera"), 2: ("Lab 2: Capture image", "C = capture photo (saved in the output folder)"),
        3: ("Lab 3: Grayscale", "Compare the original with its grayscale version"), 4: ("Lab 4: Blur", "K = change kernel size (3, 5, 9)"),
        5: ("Lab 5: Face detection", "P = change scaleFactor / minNeighbors"), 6: ("Lab 6: Resolution and FPS", "R = switch 640x480 / 1280x720"),
        7: ("Lab 7: Record video", "V = record 10 s, then play back"), 8: ("Integrated practical", "Grayscale + detection + boxes + count + FPS")}  # mode -> (title, hint)

def panel(img, lines, x, y, width=None, scale=0.55, lh=26):
    """Text on a semi-transparent dark panel (readable on any background)."""
    w = width or max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in lines) + 20   # Panel width = longest line + padding
    roi = img[y:y + lh * len(lines) + 5, x:x + w]                                        # Region of the image behind the text
    roi[:] = cv2.addWeighted(roi, 0.4, np.zeros_like(roi), 0.6, 0)                       # Darken it (40% image + 60% black)
    for i, (t, c) in enumerate(lines):                                                   # Write each line in its own colour
        cv2.putText(img, t, (x + 10, y + lh * (i + 1) - 7), FONT, scale, c, 1, cv2.LINE_AA)

def letterbox(img, w, h):
    """Fit an image into w x h without stretching (black bars fill the rest)."""
    s = min(w / img.shape[1], h / img.shape[0])                                          # Scale that fits both width and height
    small, out = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s)))), np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2                        # Top-left corner that centres the image
    out[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small                          # Paste it on the black canvas
    return out

class Source:
    """Frames from a webcam, photo, folder of photos or video - every lab treats them the same."""
    def __init__(self, src):
        self.kind, self.cap, self.imgs, self.names, self.i, self.size = None, None, [], [], 0, RES[0]   # kind stays None if nothing opens
        if isinstance(src, int):                       # A number = webcam index. DirectShow is more reliable on Windows
            for args in ((src, cv2.CAP_DSHOW), (src,)):                                  # Try DirectShow first, then the default backend
                cap = cv2.VideoCapture(*args); cap.set(3, 640); cap.set(4, 480)          # 3 = width, 4 = height
                if cap.isOpened() and cap.read()[0]: self.kind, self.cap = "webcam", cap; return   # Works only if a frame can be read
                cap.release()
            return
        p = Path(src)                                  # Otherwise src is a photo, a folder of photos or a video file
        for f in (sorted(p.iterdir()) if p.is_dir() else [p]):                           # Folder -> every file in it; file -> just that file
            if f.suffix.lower() in IMG and (im := cv2.imread(str(f))) is not None:       # Keep only images that load correctly
                self.imgs.append(im); self.names.append(f.name)
        cap = cv2.VideoCapture(str(p)) if p.suffix.lower() in VID else None              # Video file?
        if self.imgs: self.kind = "photo"
        elif cap is not None and cap.isOpened(): self.kind, self.cap, self.names = "video", cap, [p.name]

    def label(self):                                   # Text shown at the bottom of the window
        return "Source: webcam" if self.kind == "webcam" else f"Source: {self.kind} ({self.names[self.i]})"

    def read(self):                                    # Returns (ok, frame) like cv2.VideoCapture.read()
        if self.kind == "webcam": return self.cap.read()
        time.sleep(0.03)                               # Photo / video: limit to about 30 frames per second
        if self.kind == "photo": return True, letterbox(self.imgs[self.i], *self.size)   # Same photo again and again = a "live" feed
        ok, f = self.cap.read()
        if not ok: self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, f = self.cap.read()     # End of video -> start again
        return ok, (letterbox(f, *self.size) if ok else None)

    def set_size(self, w, h):                          # Lab 6: change resolution
        self.size = (w, h)                             # Photos / videos are resized to this
        if self.kind == "webcam": self.cap.set(3, w); self.cap.set(4, h)                 # The webcam is asked for this size

def play(path):
    """Lab 7: play the saved video to verify it (Q skips)."""
    cap = cv2.VideoCapture(str(path))
    while (r := cap.read())[0]:                        # Read frames until the video ends
        cv2.imshow("Playback (Q to skip)", r[1])
        if cv2.waitKey(33) & 0xFF == ord("q"): break   # 33 ms per frame is about 30 FPS
    cap.release(); cv2.destroyWindow("Playback (Q to skip)")

def main():
    ap = argparse.ArgumentParser(description="Webcam CV Lab Suite")
    ap.add_argument("--source", help="camera index, photo, folder of photos or video file")
    a = ap.parse_args().source
    src = Source(0 if a is None else int(a) if a.isdigit() else a)                       # No option = webcam 0
    if not src.kind and INP.is_dir(): print("Could not open the chosen source. Trying the 'input' folder ..."); src = Source(str(INP))
    if not src.kind: sys.exit(f"Error: no webcam and no photos found.\nPut .jpg/.png photos in: {INP}")
    OUT.mkdir(exist_ok=True)                           # Create the output folder if it does not exist
    print(src.label(), "\nPhotos and videos are saved in:", OUT)
    cascade = cv2.CascadeClassifier(getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml")   # Haar face detector
    if cascade.empty(): print('Warning: Haar cascade unavailable. Run: py -m pip install "opencv-python<5"')
    mode, ki, pi, ri, rec, rec_t, msg, msg_t, fps, prev = 1, 0, 0, 0, None, 0, "", 0, 0.0, time.time()  # State: lab, kernel/preset/resolution index, recorder, message, FPS
    cv2.namedWindow("Webcam Labs", cv2.WINDOW_AUTOSIZE)  # One window used by every lab
    while True:                                        # ---- Main loop: one iteration = one frame ----
        ok, raw = src.read()                           # raw = clean frame (used for saving photos / video)
        if not ok or raw is None: break
        now = time.time()
        fps, prev = (0.9 * fps + 0.1 / (now - prev) if now > prev else fps), now          # FPS = 1 / frame time, averaged to avoid flicker
        frame, (h, w) = raw.copy(), raw.shape[:2]      # frame = copy we draw on; h, w = ACTUAL resolution
        info, tags, view = [(LABS[mode][0], GREEN), (f"FPS: {fps:.0f}", YELLOW), (f"Res: {w}x{h}", YELLOW)], [], frame   # Text lines for the top-left panel
        if mode == 3:                                                  # ---- Lab 3: grayscale ----
            g = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)  # Colour -> gray (1 channel) -> back to 3 channels to join
            view, tags = np.hstack((frame, g)), [("Original", 0), ("Grayscale", w)]        # Original | Grayscale side by side
        elif mode == 4:                                                # ---- Lab 4: Gaussian blur (bigger kernel = smoother) ----
            n = KERNELS[ki]
            view, tags = np.hstack((frame, cv2.GaussianBlur(frame, (n, n), 0))), [("Original", 0), (f"Blurred ({n},{n})", w)]
            info.append((f"Kernel: ({n},{n})", YELLOW))
        elif mode in (5, 8):                                           # ---- Lab 5 / Integrated: Haar face detection ----
            sf, mn = PRESETS[pi] if mode == 5 else (1.05, 8)           # scaleFactor: smaller = finds more. minNeighbors: higher = stricter
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))               # Grayscale + better contrast in dim light
            faces = [] if cascade.empty() else cascade.detectMultiScale(gray, sf, mn, minSize=(w // 8, w // 8))  # Ignore tiny false hits (wallpaper)
            for i, (x, y, fw, fh) in enumerate(faces, 1):              # Each face = corner (x, y), width fw, height fh
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), GREEN, 2)                   # Bounding box
                cv2.putText(frame, f"Person {i}", (x, max(y - 10, 20)), FONT, 0.7, GREEN, 2, cv2.LINE_AA)
            info += [(f"Faces detected: {len(faces)}", YELLOW), (f"scaleFactor: {sf}  minNeighbors: {mn}", YELLOW)]   # Face count + settings
            if cascade.empty(): info.append(("Detector unavailable - see terminal", RED))
        if rec: info.append((f"REC {max(10 - (now - rec_t), 0):.0f}s", RED))                # Recording countdown
        if now < msg_t: info.append((msg, GREEN))                      # Short message such as "Photo saved!"
        vh, vw = view.shape[:2]                        # Size of the final image (wider for side-by-side labs)
        panel(view, info, 0, 0)                        # Top-left information panel
        for t, x in tags: panel(view, [(t, WHITE)], x, vh - 140)       # "Original" / "Grayscale" labels above the bottom bar
        panel(view, [(LABS[mode][1], WHITE), (src.label(), WHITE), ("1-8 Lab  C Photo  K Kernel  P Preset  R Resolution", WHITE),
                     ("V Record  N Next photo  Q Quit", WHITE)], 0, vh - 108, vw, 0.5, 25)   # Bottom bar: hint, source, key list
        if rec:                                                        # ---- Lab 7: recording (works in any lab) ----
            rec.write(raw)                             # Save the clean frame (without text)
            if now - rec_t >= 10: rec.release(); rec = None; print("Saved:", OUT / "video.mp4"); play(OUT / "video.mp4")   # 10 s done -> save + play back
        cv2.imshow("Webcam Labs", view)                # Show the result
        k = cv2.waitKey(1) & 0xFF                      # ---- Keyboard: wait 1 ms for a key (255 = none) ----
        ch = chr(k).lower() if k != 255 else " "
        if ch in ("q", "\x1b"): break                  # Q or ESC = quit
        elif ch in "12345678": mode = int(ch)          # Number = switch lab instantly
        elif ch == "k": ki, mode = (ki + 1) % len(KERNELS), 4                            # Lab 4: next blur kernel
        elif ch == "p": pi, mode = (pi + 1) % len(PRESETS), 5                            # Lab 5: next detector setting
        elif ch == "r": ri, mode, fps = (ri + 1) % 2, 6, 0.0; src.set_size(*RES[ri])     # Lab 6: switch resolution, restart FPS average
        elif ch == "n" and src.kind == "photo": src.i = (src.i + 1) % len(src.imgs)      # Next photo in the folder
        elif ch == "c":                                                # ---- Lab 2: save a photo ----
            path = OUT / f"photo_{int(now)}.jpg"; saved = cv2.imwrite(str(path), raw)    # Clean frame, named by time
            msg, msg_t, mode = ("Photo saved!" if saved else "SAVE FAILED"), now + 2, 2  # Show the message for 2 seconds
            print("Saved:" if saved else "FAILED:", path)
        elif ch == "v" and not rec:                                    # ---- Lab 7: start recording ----
            rec = cv2.VideoWriter(str(OUT / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 5 else 20, (w, h))   # mp4 file, fps, frame size
            rec_t, mode = now, 7
    if rec: rec.release()                              # ---- Clean up: close files, free the camera, close windows ----
    if src.cap: src.cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()