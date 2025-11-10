import streamlit as st
import cv2
import numpy as np

# --- Core Sketch Function with Adjustable Parameters ---
def create_simple_sketch(img_array, ksize, alpha, is_color_sketch=False):
    """
    Converts a BGR image (NumPy array) into a pencil sketch.

    Args:
        img_array (np.ndarray): The input color image in BGR format.
        ksize (int): The kernel size for Gaussian blur (must be odd). Controls softness.
        alpha (float): Contrast control (scaling factor).
        is_color_sketch (bool): If True, returns a blended color sketch.
    
    Returns:
        np.ndarray: The resulting sketch image (Grayscale or BGR).
    """
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    
    # 2. Invert the grayscale image
    inverted = cv2.bitwise_not(gray)
    
    # 3. Apply Gaussian blur to the inverted image
    blurred = cv2.GaussianBlur(inverted, (ksize, ksize), 0)
    
    # 4. Create the sketch using the Color Dodge blend mode formula:
    # Sketch = Gray_Image / (255 - Blurred_Inverted_Image).
    sketch_gray = cv2.divide(gray, 255 - blurred, scale=256)
    
    # 5. Contrast Enhancement
    sketch_gray = cv2.convertScaleAbs(sketch_gray, alpha=alpha, beta=0)
    
    if is_color_sketch:
        # 6. Create Color Sketch by blending the grayscale sketch with the original image
        
        # Convert grayscale sketch back to BGR to enable blending
        sketch_color = cv2.cvtColor(sketch_gray, cv2.COLOR_GRAY2BGR)
        
        # Blend the color sketch with the original color image for a subtle color effect
        # We use the original image's color information (B, G, R channels)
        
        # Create a blurred color version of the original image
        color_blurred = cv2.GaussianBlur(img_array, (ksize, ksize), 0)

        # Blend the grayscale sketch (now colorized) with the blurred color image
        # This adds color back without losing the pencil texture
        final_sketch = cv2.addWeighted(sketch_color, 0.7, color_blurred, 0.3, 0)
        
        return final_sketch
    
    return sketch_gray

# --- Streamlit Application Layout ---
def main():
    st.set_page_config(
        page_title="Adjustable Pencil Sketch App",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("🎨 Advanced Pencil Sketch Converter")
    st.markdown("Upload an image and fine-tune the sketch parameters for custom results.")
    st.divider()

    # --- Sidebar for Controls ---
    st.sidebar.header("Sketch Controls")
    
    sketch_type = st.sidebar.radio(
        "Select Sketch Type",
        ("Grayscale Sketch", "Color Pencil Sketch"),
        index=0,
        help="Choose between a traditional grayscale sketch or one with subtle colors from the original image."
    )
    is_color_sketch = (sketch_type == "Color Pencil Sketch")

    # Slider for Blur Kernel Size (Controls softness)
    # Must be an odd number, so we step by 2
    ksize = st.sidebar.slider(
        'Blur Kernel Size (Softness)', 
        1, 99, 61, 
        step=2,
        help="Higher values make the lines softer and more diffused, like a charcoal drawing. Must be an odd number."
    )
    
    # Slider for Contrast Enhancement
    alpha = st.sidebar.slider(
        'Contrast Enhancement', 
        0.5, 3.0, 1.1, 
        step=0.1,
        help="Adjusts the intensity of the dark lines. Higher values create a sharper, darker sketch."
    )

    st.sidebar.markdown("---")
    st.sidebar.info("Upload an image in the main area to begin.")
    # --- End Sidebar ---

    # File uploader widget
    uploaded_file = st.file_uploader(
        "Upload an Image (PNG, JPG, JPEG)", 
        type=["png", "jpg", "jpeg"],
        help="Please upload an image file from your computer."
    )

    if uploaded_file is not None:
        try:
            # Read file contents and convert to a NumPy array
            file_bytes = uploaded_file.read()
            np_array = np.frombuffer(file_bytes, np.uint8)
            original_image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

            if original_image is None:
                st.error("Error: Could not decode the image. Please ensure it's a valid image file.")
                return

            # --- Process Image ---
            with st.spinner(f'Generating {sketch_type} with current settings...'):
                sketch_image = create_simple_sketch(original_image, ksize, alpha, is_color_sketch)
            
            # Convert original image from BGR (OpenCV) to RGB (Streamlit display)
            original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns(2)

            # Display Original Image
            with col1:
                st.subheader("Original Image")
                st.image(original_rgb, caption=uploaded_file.name, use_column_width=True)

            # Display Sketch Image
            with col2:
                st.subheader(f"Result: {sketch_type}")
                
                # Check if the result is a grayscale (2D) or color (3D) image for display
                if len(sketch_image.shape) == 3:
                    # If color sketch, convert from BGR to RGB for Streamlit display
                    sketch_display = cv2.cvtColor(sketch_image, cv2.COLOR_BGR2RGB)
                else:
                    # If grayscale, Streamlit handles the 2D array directly
                    sketch_display = sketch_image
                
                st.image(sketch_display, caption=f"{sketch_type}", use_column_width=True)

            st.success("Sketch generated successfully! Try adjusting the controls on the left.")
            
            # --- Download Button ---
            # Use appropriate file extension and encoding based on sketch type
            extension = ".jpg"
            mime_type = "image/jpeg"
            
            # Prepare image data for download
            is_success, buffer = cv2.imencode(extension, sketch_image)
            
            if is_success:
                download_name = f"{uploaded_file.name.split('.')[0]}_{'color' if is_color_sketch else 'gray'}_sketch{extension}"
                st.download_button(
                    label=f"Download {sketch_type}",
                    data=buffer.tobytes(),
                    file_name=download_name,
                    mime=mime_type
                )
            else:
                st.error("Could not create download file.")

        except Exception as e:
            st.error(f"An unexpected error occurred during processing: {e}")
            st.warning("Please ensure the uploaded file is a valid and uncorrupted image.")

    else:
        st.info("Upload an image file above to begin the conversion.")

if __name__ == "__main__":
    main()