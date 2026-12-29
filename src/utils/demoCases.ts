export interface SyntheticDemoReport {
  id: string;
  title: string;
  modality: string;
  region: string;
  summary: string;
  text: string;
}

export const SYNTHETIC_DEMO_REPORTS: SyntheticDemoReport[] = [
  {
    id: 'demo-kub-stone',
    title: 'Ultrasound KUB Report (Left Renal Calculus)',
    modality: 'Ultrasound',
    region: 'Left Kidney · Lower Pole',
    summary: 'Synthetic hackathon demo case documenting a 6 mm calculus in the left lower pole.',
    text: `ULTRASOUND KUB REPORT (SYNTHETIC DEMO CASE)
Patient ID: [DE-IDENTIFIED]
Study Date: 2026-12-28

FINDINGS:
Right kidney: Normal in size (10.2 cm), shape, and corticomedullary differentiation. No calculus, cyst, or hydronephrosis seen.
Left kidney: Normal in overall size (10.4 cm). A calculus (stone) of 6 mm noted in the lower pole with mild posterior acoustic shadowing. No gross hydronephrosis or perinephric collection.
Urinary bladder: Adequately distended with smooth wall. No focal intraluminal lesion.

IMPRESSION:
Left renal calculus (6 mm) in the lower pole.
Normal right kidney.`,
  },
  {
    id: 'demo-normal-cxr',
    title: 'Chest Radiograph Report (Normal / Negation Test)',
    modality: 'X-ray',
    region: 'Thorax · Bilateral Lungs',
    summary: 'Verifies negation preservation: "No focal lesion or consolidation" produces zero markers.',
    text: `DIGITAL CHEST RADIOGRAPH REPORT (PA VIEW - SYNTHETIC DEMO)
Patient ID: [DE-IDENTIFIED]
Study Date: 2026-12-28

FINDINGS:
Lungs are well-expanded and clear bilaterally. No focal lesion, nodule, consolidation, or pleural effusion.
No pneumothorax detected.
Cardiac silhouette and mediastinal contours are within normal limits.
Visualized bony thorax shows no acute fracture.

IMPRESSION:
Unremarkable chest radiograph. No focal pulmonary abnormality.`,
  },
  {
    id: 'demo-brain-mri',
    title: 'Brain MRI Report (Left Frontal Focus)',
    modality: 'MRI',
    region: 'Brain · Left Frontal Lobe',
    summary: 'Documents an 8 mm T2/FLAIR focus in the left frontal subcortical white matter.',
    text: `MRI BRAIN REPORT (WITHOUT CONTRAST - SYNTHETIC DEMO)
Patient ID: [DE-IDENTIFIED]
Study Date: 2026-12-28

FINDINGS:
Cerebral parenchyma: A small 8 mm T2/FLAIR hyperintense focal lesion is noted in the left frontal lobe subcortical white matter. No mass effect or midline shift.
No acute intracranial hemorrhage or restricted diffusion.
Ventricles and sulci are normal in caliber.
Cerebellum and brainstem appear unremarkable.

IMPRESSION:
Small 8 mm nonspecific focal lesion in the left frontal lobe; clinical correlation and follow-up recommended.`,
  },
  {
    id: 'demo-cxr-opacity',
    title: 'Chest CT Report (Right Lower Lobe Opacity)',
    modality: 'CT Scan',
    region: 'Right Lung · Lower Lobe',
    summary: 'Documents a 14 mm ground-glass opacity in the right lower lobe.',
    text: `CT THORAX REPORT (SYNTHETIC DEMO)
Patient ID: [DE-IDENTIFIED]
Study Date: 2026-12-28

FINDINGS:
Right lung: A 14 mm ground-glass opacity is noted in the posterior basal segment of the right lower lobe. No cavitation.
Left lung: Clear. No focal nodule or consolidation.
No pleural effusion or mediastinal lymphadenopathy.
Trachea and mainstem bronchi are patent.

IMPRESSION:
14 mm right lower lobe ground-glass opacity. Recommend follow-up chest CT per clinical guidelines.`,
  },
];
