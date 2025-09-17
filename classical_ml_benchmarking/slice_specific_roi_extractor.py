#!/usr/bin/env python3
"""
Slice-Specific ROI Coordinate Extractor
Based on medical literature and brain atlases for DaTSCAN SPECT analysis
"""

import pandas as pd
import numpy as np
import pydicom
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class SliceSpecificROIExtractor:
    """
    Extracts slice-specific ROI coordinates based on anatomical knowledge
    and medical literature for DaTSCAN SPECT analysis
    """
    
    def __init__(self):
        self.anatomical_mapping = self._create_anatomical_mapping()
        self.roi_templates = self._create_roi_templates()
        
    def _create_anatomical_mapping(self) -> Dict[int, Dict]:
        """
        Create anatomical mapping based on medical literature
        Slice positions relative to AC-PC line (Anterior Commissure-Posterior Commissure)
        """
        return {
            # Posterior slices (29-35): More putamen, less caudate
            29: {'region': 'posterior_putamen', 'putamen_prominence': 0.9, 'caudate_prominence': 0.1, 'y_offset': -0.15},
            30: {'region': 'posterior_putamen', 'putamen_prominence': 0.9, 'caudate_prominence': 0.1, 'y_offset': -0.12},
            31: {'region': 'posterior_putamen', 'putamen_prominence': 0.85, 'caudate_prominence': 0.15, 'y_offset': -0.09},
            32: {'region': 'posterior_putamen', 'putamen_prominence': 0.8, 'caudate_prominence': 0.2, 'y_offset': -0.06},
            33: {'region': 'posterior_putamen', 'putamen_prominence': 0.75, 'caudate_prominence': 0.25, 'y_offset': -0.03},
            34: {'region': 'posterior_putamen', 'putamen_prominence': 0.7, 'caudate_prominence': 0.3, 'y_offset': 0.0},
            35: {'region': 'posterior_putamen', 'putamen_prominence': 0.65, 'caudate_prominence': 0.35, 'y_offset': 0.03},
            
            # Middle slices (36-42): Balanced putamen/caudate
            36: {'region': 'middle_striatum', 'putamen_prominence': 0.6, 'caudate_prominence': 0.4, 'y_offset': 0.06},
            37: {'region': 'middle_striatum', 'putamen_prominence': 0.55, 'caudate_prominence': 0.45, 'y_offset': 0.09},
            38: {'region': 'middle_striatum', 'putamen_prominence': 0.5, 'caudate_prominence': 0.5, 'y_offset': 0.12},
            39: {'region': 'middle_striatum', 'putamen_prominence': 0.5, 'caudate_prominence': 0.5, 'y_offset': 0.15},
            40: {'region': 'middle_striatum', 'putamen_prominence': 0.5, 'caudate_prominence': 0.5, 'y_offset': 0.18},
            41: {'region': 'middle_striatum', 'putamen_prominence': 0.5, 'caudate_prominence': 0.5, 'y_offset': 0.21},
            42: {'region': 'middle_striatum', 'putamen_prominence': 0.5, 'caudate_prominence': 0.5, 'y_offset': 0.24},
            
            # Anterior slices (43-49): More caudate, less putamen
            43: {'region': 'anterior_caudate', 'putamen_prominence': 0.45, 'caudate_prominence': 0.55, 'y_offset': 0.27},
            44: {'region': 'anterior_caudate', 'putamen_prominence': 0.4, 'caudate_prominence': 0.6, 'y_offset': 0.30},
            45: {'region': 'anterior_caudate', 'putamen_prominence': 0.35, 'caudate_prominence': 0.65, 'y_offset': 0.33},
            46: {'region': 'anterior_caudate', 'putamen_prominence': 0.3, 'caudate_prominence': 0.7, 'y_offset': 0.36},
            47: {'region': 'anterior_caudate', 'putamen_prominence': 0.25, 'caudate_prominence': 0.75, 'y_offset': 0.39},
            48: {'region': 'anterior_caudate', 'putamen_prominence': 0.2, 'caudate_prominence': 0.8, 'y_offset': 0.42},
            49: {'region': 'anterior_caudate', 'putamen_prominence': 0.15, 'caudate_prominence': 0.85, 'y_offset': 0.45},
            
            # Most anterior slices (50-59): Primarily caudate
            50: {'region': 'anterior_caudate', 'putamen_prominence': 0.1, 'caudate_prominence': 0.9, 'y_offset': 0.48},
            51: {'region': 'anterior_caudate', 'putamen_prominence': 0.1, 'caudate_prominence': 0.9, 'y_offset': 0.51},
            52: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.54},
            53: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.57},
            54: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.60},
            55: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.63},
            56: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.66},
            57: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.69},
            58: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.72},
            59: {'region': 'anterior_caudate', 'putamen_prominence': 0.05, 'caudate_prominence': 0.95, 'y_offset': 0.75},
        }
    
    def _create_roi_templates(self) -> Dict[str, Dict]:
        """
        Create ROI templates based on brain atlas coordinates
        Coordinates normalized to 0-1 (relative to image dimensions)
        """
        return {
            'L_Putamen': {
                'base_center': (0.25, 0.5),  # Left side, middle height
                'base_size': (0.12, 0.18),   # Width, Height
                'anatomical_notes': 'Lentiform nucleus, lateral to caudate'
            },
            'R_Putamen': {
                'base_center': (0.75, 0.5),  # Right side, middle height
                'base_size': (0.12, 0.18),   # Width, Height
                'anatomical_notes': 'Lentiform nucleus, lateral to caudate'
            },
            'L_Caudate': {
                'base_center': (0.3, 0.3),   # Left side, upper region
                'base_size': (0.08, 0.12),   # Width, Height
                'anatomical_notes': 'Caudate nucleus head, medial to putamen'
            },
            'R_Caudate': {
                'base_center': (0.7, 0.3),   # Right side, upper region
                'base_size': (0.08, 0.12),   # Width, Height
                'anatomical_notes': 'Caudate nucleus head, medial to putamen'
            },
            'Occipital': {
                'base_center': (0.5, 0.8),   # Center, posterior
                'base_size': (0.2, 0.15),    # Width, Height
                'anatomical_notes': 'Occipital cortex, reference region'
            }
        }
    
    def get_slice_specific_roi_coordinates(self, slice_idx: int, image_shape: Tuple[int, int]) -> Dict[str, Dict]:
        """
        Generate slice-specific ROI coordinates based on anatomical knowledge
        
        Args:
            slice_idx: Slice index (29-59)
            image_shape: (height, width) of the image
            
        Returns:
            Dictionary of ROI coordinates for the specific slice
        """
        height, width = image_shape
        
        # Get anatomical mapping for this slice
        if slice_idx not in self.anatomical_mapping:
            raise ValueError(f"Slice {slice_idx} not in anatomical mapping (29-59)")
        
        anatomy = self.anatomical_mapping[slice_idx]
        roi_coords = {}
        
        for roi_name, template in self.roi_templates.items():
            # Get base coordinates
            base_center_x, base_center_y = template['base_center']
            base_size_x, base_size_y = template['base_size']
            
            # Apply slice-specific adjustments
            if 'Putamen' in roi_name:
                # Putamen adjustments based on slice position
                prominence = anatomy['putamen_prominence']
                y_adjustment = anatomy['y_offset']
                
                # Size adjustment based on prominence
                size_multiplier = 0.5 + (prominence * 0.5)  # 0.5 to 1.0
                
                # Position adjustment
                adjusted_center_y = base_center_y + y_adjustment
                
            elif 'Caudate' in roi_name:
                # Caudate adjustments based on slice position
                prominence = anatomy['caudate_prominence']
                y_adjustment = anatomy['y_offset']
                
                # Size adjustment based on prominence
                size_multiplier = 0.5 + (prominence * 0.5)  # 0.5 to 1.0
                
                # Position adjustment (caudate moves more anterior)
                adjusted_center_y = base_center_y + y_adjustment - 0.1
                
            else:  # Occipital
                # Occipital is consistent across slices
                size_multiplier = 1.0
                adjusted_center_y = base_center_y
                y_adjustment = 0
            
            # Apply size adjustments
            adjusted_size_x = base_size_x * size_multiplier
            adjusted_size_y = base_size_y * size_multiplier
            
            # Convert to pixel coordinates
            pixel_center_x = int(base_center_x * width)
            pixel_center_y = int(adjusted_center_y * height)
            pixel_size_x = int(adjusted_size_x * width)
            pixel_size_y = int(adjusted_size_y * height)
            
            # Calculate ROI bounds
            x1 = max(0, pixel_center_x - pixel_size_x // 2)
            y1 = max(0, pixel_center_y - pixel_size_y // 2)
            x2 = min(width, pixel_center_x + pixel_size_x // 2)
            y2 = min(height, pixel_center_y + pixel_size_y // 2)
            
            # Ensure minimum ROI size
            if (x2 - x1) < 5 or (y2 - y1) < 5:
                x1 = max(0, pixel_center_x - 5)
                y1 = max(0, pixel_center_y - 5)
                x2 = min(width, pixel_center_x + 5)
                y2 = min(height, pixel_center_y + 5)
            
            roi_coords[roi_name] = {
                'coordinates': (x1, y1, x2, y2),
                'center': (pixel_center_x, pixel_center_y),
                'size': (pixel_size_x, pixel_size_y),
                'anatomical_info': {
                    'region': anatomy['region'],
                    'prominence': anatomy['putamen_prominence'] if 'Putamen' in roi_name else anatomy['caudate_prominence'],
                    'y_offset': y_adjustment,
                    'size_multiplier': size_multiplier
                }
            }
        
        return roi_coords
    
    def extract_roi_features(self, image_slice: np.ndarray, roi_coords: Dict[str, Dict]) -> Dict[str, float]:
        """
        Extract features from ROI regions
        
        Args:
            image_slice: 2D image slice
            roi_coords: ROI coordinates for this slice
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        for roi_name, roi_info in roi_coords.items():
            x1, y1, x2, y2 = roi_info['coordinates']
            
            # Extract ROI region
            roi_region = image_slice[y1:y2, x1:x2]
            
            if roi_region.size == 0:
                # Empty ROI, set features to 0
                features.update({
                    f'{roi_name}_mean': 0.0,
                    f'{roi_name}_std': 0.0,
                    f'{roi_name}_var': 0.0,
                    f'{roi_name}_min': 0.0,
                    f'{roi_name}_max': 0.0,
                    f'{roi_name}_range': 0.0,
                    f'{roi_name}_median': 0.0,
                    f'{roi_name}_skewness': 0.0,
                    f'{roi_name}_kurtosis': 0.0,
                    f'{roi_name}_p5': 0.0,
                    f'{roi_name}_p95': 0.0,
                    f'{roi_name}_area': 0.0
                })
                continue
            
            # Calculate statistical features
            features[f'{roi_name}_mean'] = float(np.mean(roi_region))
            features[f'{roi_name}_std'] = float(np.std(roi_region))
            features[f'{roi_name}_var'] = float(np.var(roi_region))
            features[f'{roi_name}_min'] = float(np.min(roi_region))
            features[f'{roi_name}_max'] = float(np.max(roi_region))
            features[f'{roi_name}_range'] = float(np.max(roi_region) - np.min(roi_region))
            features[f'{roi_name}_median'] = float(np.median(roi_region))
            
            # Calculate higher-order moments
            if np.std(roi_region) > 0:
                features[f'{roi_name}_skewness'] = float(self._calculate_skewness(roi_region))
                features[f'{roi_name}_kurtosis'] = float(self._calculate_kurtosis(roi_region))
            else:
                features[f'{roi_name}_skewness'] = 0.0
                features[f'{roi_name}_kurtosis'] = 0.0
            
            # Calculate percentiles
            features[f'{roi_name}_p5'] = float(np.percentile(roi_region, 5))
            features[f'{roi_name}_p95'] = float(np.percentile(roi_region, 95))
            
            # Calculate area
            features[f'{roi_name}_area'] = float(roi_region.size)
        
        return features
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness"""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis"""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def process_dicom_volume(self, dicom_path: str) -> Dict[str, Dict]:
        """
        Process a DICOM volume and extract slice-specific features
        
        Args:
            dicom_path: Path to DICOM file
            
        Returns:
            Dictionary of slice-specific features
        """
        try:
            # Load DICOM
            ds = pydicom.dcmread(dicom_path)
            volume = ds.pixel_array
            
            # Handle 3D vs 2D
            if len(volume.shape) == 3:
                # 3D volume
                num_slices = volume.shape[0]
            else:
                # 2D slice
                num_slices = 1
                volume = volume.reshape(1, *volume.shape)
            
            all_features = {}
            
            # Process each slice
            for slice_idx in range(num_slices):
                if len(volume.shape) == 3:
                    image_slice = volume[slice_idx]
                else:
                    image_slice = volume
                
                # Get slice-specific ROI coordinates
                actual_slice_idx = slice_idx + 29  # Map to our slice range (29-59)
                if actual_slice_idx > 59:
                    continue
                
                roi_coords = self.get_slice_specific_roi_coordinates(actual_slice_idx, image_slice.shape)
                
                # Extract features
                slice_features = self.extract_roi_features(image_slice, roi_coords)
                
                # Add slice prefix
                for feature_name, value in slice_features.items():
                    all_features[f'slice_{actual_slice_idx}_{feature_name}'] = value
            
            return all_features
            
        except Exception as e:
            print(f"Error processing {dicom_path}: {e}")
            return {}
    
    def create_slice_specific_dataset(self, data_dir: str, output_file: str = "slice_specific_dataset.csv"):
        """
        Create a new dataset with slice-specific ROI coordinates
        
        Args:
            data_dir: Directory containing DICOM files
            output_file: Output CSV file path
        """
        print("🚀 Creating slice-specific dataset...")
        print("=" * 60)
        
        data_path = Path(data_dir)
        all_data = []
        
        # Process control group
        control_dir = data_path / "control" / "PPMI"
        if control_dir.exists():
            print(f"Processing control group: {control_dir}")
            for patient_dir in control_dir.iterdir():
                if patient_dir.is_dir():
                    for dcm_file in patient_dir.glob("*.dcm"):
                        print(f"  Processing: {dcm_file.name}")
                        features = self.process_dicom_volume(str(dcm_file))
                        if features:
                            features['patient_id'] = patient_dir.name
                            features['diagnosis'] = 0  # Control
                            all_data.append(features)
        
        # Process PD group
        pd_dir = data_path / "PD" / "PPMI"
        if pd_dir.exists():
            print(f"Processing PD group: {pd_dir}")
            for dcm_file in pd_dir.glob("*.dcm"):
                print(f"  Processing: {dcm_file.name}")
                features = self.process_dicom_volume(str(dcm_file))
                if features:
                    features['patient_id'] = dcm_file.stem
                    features['diagnosis'] = 1  # PD
                    all_data.append(features)
        
        # Create DataFrame
        if all_data:
            df = pd.DataFrame(all_data)
            df = df.fillna(0)  # Fill missing values
            
            # Save dataset
            df.to_csv(output_file, index=False)
            print(f"✅ Dataset created: {output_file}")
            print(f"   Shape: {df.shape}")
            print(f"   Features: {df.shape[1] - 2}")  # Exclude patient_id and diagnosis
            print(f"   Samples: {df.shape[0]}")
            print(f"   Control: {len(df[df['diagnosis'] == 0])}")
            print(f"   PD: {len(df[df['diagnosis'] == 1])}")
        else:
            print("❌ No data processed")
        
        return df if all_data else None

def main():
    """Main function to test the slice-specific ROI extractor"""
    print("🧠 SLICE-SPECIFIC ROI COORDINATE EXTRACTOR")
    print("=" * 60)
    print("Based on medical literature and brain atlases")
    print("=" * 60)
    
    # Initialize extractor
    extractor = SliceSpecificROIExtractor()
    
    # Test with a sample slice
    print("Testing slice-specific coordinates...")
    test_shape = (91, 109)  # Typical brain image shape
    
    for slice_idx in [29, 35, 42, 49, 59]:  # Test different slices
        print(f"\nSlice {slice_idx}:")
        roi_coords = extractor.get_slice_specific_roi_coordinates(slice_idx, test_shape)
        
        for roi_name, coords in roi_coords.items():
            x1, y1, x2, y2 = coords['coordinates']
            anatomy = coords['anatomical_info']
            print(f"  {roi_name}: ({x1},{y1}) to ({x2},{y2}) - {anatomy['region']} (prominence: {anatomy['prominence']:.2f})")
    
    print("\n✅ Slice-specific ROI coordinate system ready!")
    print("Use create_slice_specific_dataset() to process DICOM files")

if __name__ == "__main__":
    main()
