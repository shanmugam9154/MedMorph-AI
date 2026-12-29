import type { UploadedImageAsset } from '../types/medical';

export interface SampleScanPreset {
  id: string;
  title: string;
  modality: string;
  region: string;
  imagePath: string;
  fileName: string;
  description: string;
}

export const HERO_BACKDROP_PATH = '/src/assets/images/medmorph_hero_backdrop_1798447777371.jpg';

export const SAMPLE_SCANS: SampleScanPreset[] = [
  {
    id: 'sample-chest-xray',
    title: 'Chest Radiograph (PA)',
    modality: 'X-ray',
    region: 'Thorax · Lungs',
    imagePath: '/src/assets/images/sample_modality_xray_1798447778352.jpg',
    fileName: 'sample-chest-xray-pa.jpg',
    description: 'Posteroanterior digital chest radiograph reference scan.',
  },
  {
    id: 'sample-brain-mri',
    title: 'Brain MRI (Axial T1)',
    modality: 'MRI',
    region: 'Cranium · Cerebrum',
    imagePath: '/src/assets/images/sample_modality_mri_1798447780116.jpg',
    fileName: 'sample-brain-mri-axial.jpg',
    description: 'Axial T1-weighted cerebral reference slice showing ventricles and cortex.',
  },
  {
    id: 'sample-abdomen-ct',
    title: 'Abdominal CT (Axial)',
    modality: 'CT Scan',
    region: 'Abdomen · Liver',
    imagePath: '/src/assets/images/sample_modality_ct_1798447777921.jpg',
    fileName: 'sample-abdominal-ct-axial.jpg',
    description: 'Cross-sectional abdominal CT reference slice with hepatic and renal planes.',
  },
];

export async function loadSampleAsAsset(sample: SampleScanPreset): Promise<UploadedImageAsset> {
  const response = await fetch(sample.imagePath);
  if (!response.ok) {
    throw new Error(`Unable to load sample scan "${sample.title}".`);
  }
  const blob = await response.blob();
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Failed to encode sample image.'));
    reader.readAsDataURL(blob);
  });

  const base64 = dataUrl.split(',')[1] ?? '';
  return {
    fileName: sample.fileName,
    mimeType: blob.type || 'image/jpeg',
    dataUrl,
    base64,
    source: 'sample',
    sizeBytes: blob.size,
  };
}
