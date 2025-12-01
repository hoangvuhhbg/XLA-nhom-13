import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_images(image_folder="unstitchedImages1"):
    """Load all images from the specified folder"""
    folder_path = Path(image_folder)
    image_files = sorted(folder_path.glob("*.jpg"))
    
    images = []
    for img_file in image_files:
        img = cv2.imread(str(img_file))
        if img is not None:
            images.append(img)
            print(f"Loaded: {img_file.name} - Shape: {img.shape}")
        else:
            print(f"Failed to load: {img_file.name}")
    
    return images

import numpy as np
import cv2

def compute_image_gradients(image):
    """Tính gradient theo hướng x và y để dùng cho orientation và descriptor"""
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx) * 180 / np.pi
    angle[angle < 0] += 360
    return magnitude, angle

def get_gaussian_kernel(sigma, size=0):
    """Tạo Gaussian kernel (phụ trợ)"""
    if size == 0:
        size = int(2 * np.ceil(3 * sigma) + 1)
    k = cv2.getGaussianKernel(size, sigma)
    return k @ k.T

def generate_octave(image, num_scales, sigma=1.6):
    """Tạo một octave (một tầng độ phân giải) gồm nhiều ảnh mờ khác nhau"""
    images = [image]
    k = 2**(1/num_scales)
    
    for i in range(num_scales + 2):
        prev_sigma = sigma * (k**i)
        sigma_next = sigma * (k**(i+1))
        sigma_diff = np.sqrt(sigma_next**2 - prev_sigma**2)
        
        blurred = cv2.GaussianBlur(images[-1], (0, 0), sigmaX=sigma_diff, sigmaY=sigma_diff)
        images.append(blurred)
        
    return images

def find_keypoints_in_octave(images, threshold=0.01):
    """Tìm cực trị trong DoG (Difference of Gaussians)"""
    keypoints = []
    dogs = []
    
    # 1. Tính DoG
    for i in range(len(images)-1):
        dogs.append(images[i+1] - images[i])
        
    dogs = np.array(dogs)
    
    # 2. Tìm cực trị (so sánh với 26 điểm lân cận: 8 cùng tầng, 9 tầng trên, 9 tầng dưới)
    # Duyệt qua các tầng scale ở giữa (bỏ tầng đầu và cuối của DoG)
    for i in range(1, len(dogs)-1):
        h, w = dogs[i].shape
        for y in range(1, h-1):
            for x in range(1, w-1):
                val = dogs[i, y, x]
                
                # Sơ lọc biên độ (Contrast Threshold)
                if abs(val) < threshold:
                    continue
                
                # Lấy khối 3x3x3 xung quanh
                block = dogs[i-1:i+2, y-1:y+2, x-1:x+2]
                
                # Kiểm tra cực đại hoặc cực tiểu
                if val == block.max() or val == block.min():
                    keypoints.append(cv2.KeyPoint(float(x), float(y), size=10))
                    
    return keypoints

def calc_sift_descriptor_single(image, kp, magnitude, angle):
    """
    Tính descriptor 128 chiều cho 1 keypoint.
    Logic: Lấy vùng 16x16, chia thành 4x4 sub-blocks, mỗi block tính histogram 8 hướng.
    """
    x, y = int(kp.pt[0]), int(kp.pt[1])
    radius = 8 # Vùng 16x16 -> bán kính 8
    
    h, w = image.shape
    
    # Kiểm tra biên
    if x - radius < 0 or x + radius >= w or y - radius < 0 or y + radius >= h:
        return np.zeros(128)
    
    # Lấy vùng quan tâm
    mag_window = magnitude[y-radius:y+radius, x-radius:x+radius]
    ang_window = angle[y-radius:y+radius, x-radius:x+radius]
    
    # Điều chỉnh hướng theo hướng chính của keypoint (Rotation Invariance)
    
    descriptor = []
    
    # Chia thành lưới 4x4, mỗi cell kích thước 4x4 pixel
    for i in range(0, 16, 4):
        for j in range(0, 16, 4):
            # Lấy sub-block 4x4
            mag_cell = mag_window[i:i+4, j:j+4]
            ang_cell = ang_window[i:i+4, j:j+4]
            
            # Tạo histogram 8 bins (mỗi bin 45 độ)
            hist = np.zeros(8)
            for r in range(4):
                for c in range(4):
                    bin_idx = int(ang_cell[r, c] // 45) % 8
                    hist[bin_idx] += mag_cell[r, c]
            
            descriptor.extend(hist)
            
    descriptor = np.array(descriptor)
    
    # Chuẩn hóa vector (L2 norm) để chống thay đổi độ sáng
    norm = np.linalg.norm(descriptor)
    if norm > 0:
        descriptor /= norm
        
    # Thresholding các giá trị lớn quá 0.2 (theo paper SIFT) và chuẩn hóa lại
    descriptor[descriptor > 0.2] = 0.2
    norm = np.linalg.norm(descriptor)
    if norm > 0:
        descriptor /= norm
        
    return descriptor

def detect_sift_features(image):
    """
    Hàm thay thế chính: Tìm keypoints và descriptors thủ công (Simplified)
    """
    print("Running Custom SIFT (Manual Implementation)... this may take a while.")
    
    # 1. Tiền xử lý
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    gray = gray.astype(np.float32) / 255.0
    
    # 2. Scale Space & Keypoint Detection
    octave_imgs = generate_octave(gray, num_scales=3, sigma=1.6)
    keypoints = find_keypoints_in_octave(octave_imgs, threshold=0.03)
    
    if len(keypoints) > 500:
        # Sắp xếp hoặc chọn ngẫu nhiên, ở đây lấy 500 điểm đầu tìm thấy
        keypoints = keypoints[:500] 
        
    print(f"Detected {len(keypoints)} candidate keypoints.")

    # 3. Tính toán Descriptors
    magnitude, angle = compute_image_gradients(gray)
    descriptors = []
    valid_keypoints = []
    
    for kp in keypoints:
        desc = calc_sift_descriptor_single(gray, kp, magnitude, angle)
        # Nếu descriptor toàn 0 (do ở biên) thì bỏ qua
        if np.sum(desc) > 0:
            descriptors.append(desc)
            valid_keypoints.append(kp)
            
    descriptors = np.array(descriptors, dtype=np.float32)
    
    print(f"Computed descriptors for {len(valid_keypoints)} keypoints.")
    return valid_keypoints, descriptors
def crop_black_borders(img):
    """Cắt bỏ phần viền đen thừa sau khi ghép"""
    if img is None: return None
    
    # Chuyển sang ảnh xám
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Tạo mask cho các vùng không phải màu đen (pixel > 0)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    
    # Tìm contour bao quanh vùng ảnh có dữ liệu
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Lấy contour lớn nhất (chứa toàn bộ ảnh panorama)
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        
        # Cắt ảnh theo bounding box
        return img[y:y+h, x:x+w]
        
    return img

def match_features(desc1, desc2, ratio=0.8):
    """Match features using FLANN-based matcher with ratio test"""
    # FLANN parameters
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=7)
    search_params = dict(checks=50)
    
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(desc1, desc2, k=2)
    
    # Apply Lowe's ratio test
    good_matches = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < ratio * n.distance:
                good_matches.append(m)
    
    print(f"Found {len(good_matches)} good matches")
    return good_matches

def estimate_homography(kp1, kp2, matches):
    """Estimate homography matrix using RANSAC"""
    if len(matches) < 4:
        print("Not enough matches to compute homography")
        return None
    
    # Lấy tọa độ các điểm trùng nhau
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    # Sử dụng RANSAC để tính homography
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    
    if H is not None:
        inliers = np.sum(mask)
        print(f"Homography computed with {inliers} inliers out of {len(matches)} matches")
    
    return H

def create_blend_mask(img1, img2, overlap_width):
    """Tạo mask để làm mượt vùng chồng lên nhau giữa 2 ảnh khi ghép panaroma"""
    h, w = img1.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    
    if overlap_width > 0:
        # Tạo gradient trong vùng chồng lên nhau
        for i in range(overlap_width):
            alpha = i / overlap_width
            mask[:, i] = alpha
    
    return mask

def warp_and_stitch(img1, img2, H):
    
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # lấy các góc của ảnh 1 và ảnh 2
    pts1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    pts2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    
    # Biến đổi các góc của ảnh 1 theo ma trận H sang hệ tọa độ của ảnh 2 
    pts1_transformed = cv2.perspectiveTransform(pts1, H)
    
    # Tìm bounding box để chứa cả 2 ảnh
    all_pts = np.concatenate((pts2, pts1_transformed), axis=0)
    
    [x_min, y_min] = np.int32(all_pts.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_pts.max(axis=0).ravel() + 0.5)
    
    # Dịch tất cả sang toạ độ dương
    translation = np.array([[1, 0, -x_min],
                           [0, 1, -y_min],
                           [0, 0, 1]])
    
    # Warp ảnh 1
    output_size = (x_max - x_min, y_max - y_min)
    warped_img1 = cv2.warpPerspective(img1, translation.dot(H), output_size)
    
    # Tạo mark cho ảnh 1 đã warp
    mask1 = cv2.warpPerspective(np.ones_like(img1[:, :, 0], dtype=np.float32), 
                                 translation.dot(H), output_size)
    
    # Tạo canvas kết quả
    result = np.zeros((output_size[1], output_size[0], 3), dtype=np.uint8)
    
    # Tính toán vị trí cho ảnh 2
    y_start = -y_min
    y_end = -y_min + h2
    x_start = -x_min
    x_end = -x_min + w2
    
    # Tạo mark cho ảnh 2
    mask2 = np.zeros((output_size[1], output_size[0]), dtype=np.float32)
    mask2[y_start:y_end, x_start:x_end] = 1.0
    
    # Tìm vùng bị chồng lấp
    overlap = np.logical_and(mask1 > 0.5, mask2 > 0.5).astype(np.float32)
    
    # Tạo blending weights
    weight1 = mask1.copy()
    weight2 = mask2.copy()
    
    # Trong vùng chồng lấp tạogradient blending
    if np.sum(overlap) > 0:
        # Distance transform
        dist1 = cv2.distanceTransform((mask1 > 0.5).astype(np.uint8), 
                                      cv2.DIST_L2, 5)
        dist2 = cv2.distanceTransform((mask2 > 0.5).astype(np.uint8), 
                                      cv2.DIST_L2, 5)
        
        # Chuẩn hóa weights trong vùng chồng lấp
        total_dist = dist1 + dist2 + 1e-10
        weight1 = np.where(overlap > 0, dist1 / total_dist, mask1)
        weight2 = np.where(overlap > 0, dist2 / total_dist, mask2)
    
    # Blend ảnh
    for c in range(3):
        result[:, :, c] = (warped_img1[:, :, c] * weight1).astype(np.uint8)
    
    
    img2_canvas = np.zeros_like(result)
    img2_canvas[y_start:y_end, x_start:x_end] = img2
    
    for c in range(3):
        result[:, :, c] = np.clip(
            result[:, :, c] + (img2_canvas[:, :, c] * weight2).astype(np.uint8),
            0, 255
        ).astype(np.uint8)
    
    return result

def stitch_images(images):
    """Ghép nhiều ảnh với nhau (Đã sửa lỗi viền đen)"""
    if len(images) < 2:
        print("Need at least 2 images to stitch")
        return None
    
    # Chọn ảnh ở giữa làm ảnh gốc
    center_idx = len(images) // 2
    result = images[center_idx]
    
    print(f"Center image index: {center_idx}")

    # --- Ghép các ảnh bên PHẢI (Right side) ---
    for i in range(center_idx + 1, len(images)):
        print(f"\n--- Stitching image {i} (Right) ---")
        
        # 1. Cắt viền đen của ảnh kết quả trước đó để SIFT không bắt sai điểm
        result = crop_black_borders(result)
        
        # 2. Tìm điểm đặc trưng trên ảnh nền (Result) và ảnh mới (Images[i])
        kp1, desc1 = detect_sift_features(result) # Ảnh nền hiện tại
        kp2, desc2 = detect_sift_features(images[i]) # Ảnh mới cần ghép vào
        
        if desc1 is None or desc2 is None:
            print(f"Skipping image {i} due to no features found.")
            continue

        # 3. Match và ghép
        matches = match_features(desc2, desc1) # Match từ ảnh mới sang ảnh nền
        H = estimate_homography(kp2, kp1, matches)
        
        if H is not None:
            result = warp_and_stitch(images[i], result, H)
            print(f"Successfully stitched image {i}")
        else:
            print(f"Failed to stitch image {i} - Not enough matches")
    
    # --- Ghép các ảnh bên TRÁI (Left side) ---
    for i in range(center_idx - 1, -1, -1):
        print(f"\n--- Stitching image {i} (Left) ---")
        
        # 1. Cắt viền đen
        result = crop_black_borders(result)
        
        # 2. Tìm điểm đặc trưng
        kp1, desc1 = detect_sift_features(result)
        kp2, desc2 = detect_sift_features(images[i])

        if desc1 is None or desc2 is None:
            print(f"Skipping image {i} due to no features found.")
            continue
            
        # 3. Match và ghép
        matches = match_features(desc2, desc1)
        H = estimate_homography(kp2, kp1, matches)
        
        if H is not None:
            result = warp_and_stitch(images[i], result, H)
            print(f"Successfully stitched image {i}")
        else:
            print(f"Failed to stitch image {i} - Not enough matches")
    
    # Cắt viền
    result = crop_black_borders(result)
    return result


def display_panorama(panorama):
    """Display the panoramic image"""
    if panorama is None:
        print("No panorama to display")
        return
    
    # Convert BGR to RGB for matplotlib
    panorama_rgb = cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(20, 10))
    plt.imshow(panorama_rgb)
    plt.title("Panoramic Image")
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    # Save the result
    cv2.imwrite("panorama_result.jpg", panorama)
    print("\nPanorama saved as 'panorama_result.jpg'")

def main():
    """Main function to execute the panorama stitching"""
    print("=" * 60)
    print("Image Panorama Stitching using SIFT")
    print("=" * 60)
    
    # 1. Load images
    print("\n1. Loading images...")
    images = load_images("unstitchedImages1")
    
    if len(images) == 0:
        print("No images found in 'unstitchedImages' folder")
        return
    
    # 2-8. Stitch images
    print("\n2-8. Processing and stitching images...")
    panorama = stitch_images(images)
    
    # 9. Display result
    print("\n9. Displaying panorama...")
    display_panorama(panorama)

if __name__ == "__main__":
    main()