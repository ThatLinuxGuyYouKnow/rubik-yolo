import argparse
import cv2
from ultralytics import YOLO

def run_image_inference(model, image_path, output_path=None):
    """Run OBB inference on a single image and display/save results"""
 
    results = model(image_path)
    
    # Get annotated image with OBBs
    annotated_frame = results[0].plot(font_size=0.5,     
            
            line_width=1,       # thinner box borders, because the defaults were obnoxiously large
            labels=True,         
            boxes=True)
    
    # Convert BGR to RGB for correct display
    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    
    if output_path:
        cv2.imwrite(output_path, annotated_frame)
        print(f"Results saved to {output_path}")
    else:
        cv2.imshow("YOLOv8 OBB Inference", annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def run_video_inference(model, video_path, output_path=None):
    """Run OBB inference on a video file"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Error opening video file: {video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Initialize video writer if output path is specified
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("Press 'q' to quit video playback")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference on frame
        results = model(frame)
        annotated_frame = results[0].plot()
        
        # Write frame to output video
        if out:
            out.write(annotated_frame)
        
        # Display results
        cv2.imshow("YOLOv8 OBB Video Inference", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

def run_live_inference(model, output_path=None):
    """Run OBB inference on live webcam feed"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Error opening webcam")
    
    # Get camera properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Initialize video writer if output path is specified
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("Press 'q' to quit live inference")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
           
            results = model(frame)
            annotated_frame = results[0].plot( font_size=0.5,       
         
            line_width=1,        
            labels=True,        
            boxes=True)
            
            # Write frame to output video
            if out:
                out.write(annotated_frame)
            
            # Display results
            cv2.imshow("YOLOv8 OBB Live Inference", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 OBB Inference Script")
    parser.add_argument("--model", type=str, default="best.pt",
                        help="Path to OBB model file (default: yolov8n-obb.pt)")
    parser.add_argument("--output", type=str,
                        help="Output path for saving results (image/video)")
    
    # Mutually exclusive modes
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--image", type=str,
                            help="Path to input image for inference")
    mode_group.add_argument("--video", type=str,
                            help="Path to input video file for inference")
    mode_group.add_argument("--live", action="store_true",
                            help="Run inference on live webcam feed")
    
    args = parser.parse_args()
    
    # Load YOLOv8 OBB model
    try:
        model = YOLO(args.model)
        print(f"Loaded model: {args.model}")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        print("\nPlease ensure you have:")
        print("1. Installed required packages: pip install ultralytics opencv-python")
        print("2. Downloaded an OBB model (e.g., yolov8n-obb.pt) from:")
        print("   https://github.com/ultralytics/ultralytics?tab=readme-ov-file#models")
        exit(1)
    
    # Execute selected mode
    try:
        if args.image:
            run_image_inference(model, args.image, args.output)
        elif args.video:
            run_video_inference(model, args.video, args.output)
        elif args.live:
            run_live_inference(model, args.output)
    except Exception as e:
        print(f"Error during inference: {str(e)}")
        exit(1)

if __name__ == "__main__":
    main()
