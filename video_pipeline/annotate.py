"""Minimal local annotation UI; unknown frames can be excluded explicitly."""
from .data import class_schema, label_path, local_image, parse_label, read_manifest, write_manifest


def annotate(args):
    import cv2

    class_schema(args.manifest, args.names, create=True)
    rows = read_manifest(args.manifest)
    window = "Annotate: A add | U undo | S save boxes | B background | X exclude | N skip | Q quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        for index, row in enumerate(rows):
            if row["status"] in ("reviewed", "exclude") and not args.revisit:
                continue
            original = cv2.imread(str(local_image(args.manifest, row)))
            if original is None:
                raise ValueError(f"Cannot decode {row['image']}")
            height, width = original.shape[:2]
            scale = min(1.0, 1280 / width, 800 / height)
            display = cv2.resize(original, (round(width * scale), round(height * scale)))
            dh, dw = display.shape[:2]
            path = label_path(args.manifest, row)
            boxes = parse_label(path, len(args.names)) if path.exists() else []
            cls = 0
            while True:
                canvas = display.copy()
                for c, x, y, w, h in boxes:
                    p1 = (round((x - w / 2) * dw), round((y - h / 2) * dh))
                    p2 = (round((x + w / 2) * dw), round((y + h / 2) * dh))
                    cv2.rectangle(canvas, p1, p2, (0, 255, 255), 2)
                    cv2.putText(canvas, args.names[c], p1, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                cv2.putText(canvas, f"{index+1}/{len(rows)} class={cls}:{args.names[cls]} (C cycles)",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                cv2.imshow(window, canvas)
                key = cv2.waitKey(100) & 0xFF
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1 or key == ord("q"):
                    return
                if key == ord("c"):
                    cls = (cls + 1) % len(args.names)
                elif key == ord("a"):
                    x, y, w, h = cv2.selectROI(window, canvas, fromCenter=False, showCrosshair=True)
                    if w > 0 and h > 0:
                        boxes.append((cls, (x + w / 2) / dw, (y + h / 2) / dh, w / dw, h / dh))
                elif key == ord("u") and boxes:
                    boxes.pop()
                elif key == ord("n"):
                    break
                elif key == ord("x"):
                    row["status"] = "exclude"
                    write_manifest(args.manifest, rows)
                    break
                elif (key == ord("s") and boxes) or key == ord("b"):
                    if key == ord("b"):
                        boxes = []
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n"
                                            for c, x, y, w, h in boxes), encoding="utf-8")
                    row["status"] = "reviewed"
                    write_manifest(args.manifest, rows)
                    break
    finally:
        cv2.destroyAllWindows()
