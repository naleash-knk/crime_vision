import sys
import cv2


def probe(max_index=6, timeout_frames=5):
    good = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            cap.release()
            continue

        ok_frames = 0
        for _ in range(timeout_frames):
            ret, _ = cap.read()
            if ret:
                ok_frames += 1
        cap.release()
        if ok_frames > 0:
            good.append(i)

    return good


if __name__ == '__main__':
    max_idx = 6
    if len(sys.argv) > 1:
        try:
            max_idx = int(sys.argv[1])
        except ValueError:
            pass

    found = probe(max_idx)
    if found:
        print("Cameras that opened:", found)
    else:
        print("No cameras opened for indices 0..{}".format(max_idx))
