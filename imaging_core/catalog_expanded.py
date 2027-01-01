"""Research targets, not validated diagnostic indications. Legacy indices preserved."""
from .disease import Disease, CATALOG
from .anatomy import AnatomyLabel
GROUPS = {
('brain','MRI','FLAIR'): 'glioma meningioma metastasis demyelinating_lesion white_matter_hyperintensity hydrocephalus cerebral_edema',
('brain','MRI','DWI'): 'acute_ischemic_infarct restricted_diffusion',
('brain','CT',''): 'subdural_hematoma epidural_hematoma subarachnoid_hemorrhage intraventricular_hemorrhage intracerebral_hemorrhage mass_effect skull_fracture',
('head_neck','CT',''): 'sinusitis orbital_fracture facial_fracture thyroid_nodule cervical_lymphadenopathy neck_mass',
('chest','XR',''): 'atelectasis pleural_effusion pulmonary_edema cardiomegaly consolidation lung_nodule emphysema rib_fracture hilar_enlargement',
('chest','CT',''): 'pulmonary_nodule pulmonary_fibrosis bronchiectasis ground_glass_opacity pulmonary_embolism mediastinal_mass pleural_thickening lung_abscess',
('cardiovascular','US',''): 'left_ventricular_dilation pericardial_effusion ventricular_hypertrophy',
('cardiovascular','CT',''): 'aortic_aneurysm aortic_dissection coronary_calcification',
('abdomen','CT',''): 'liver_cyst hepatic_steatosis splenomegaly pancreatic_mass pancreatitis renal_mass renal_cyst hydronephrosis renal_calculus appendicitis bowel_obstruction ascites abdominal_abscess',
('abdomen','US',''): 'gallstone cholecystitis biliary_dilation',
('pelvis','MRI',''): 'prostate_lesion uterine_fibroid ovarian_mass endometrioma',
('pelvis','CT',''): 'pelvic_fracture bladder_mass pelvic_lymphadenopathy',
('spine','MRI',''): 'disc_herniation spinal_stenosis cord_compression spinal_cord_lesion vertebral_metastasis',
('spine','XR',''): 'vertebral_compression_fracture scoliosis spondylolisthesis',
('upper_limb','XR',''): 'distal_radius_fracture humerus_fracture shoulder_dislocation hand_fracture elbow_effusion',
('lower_limb','XR',''): 'femur_fracture tibia_fracture fibula_fracture ankle_dislocation hip_osteoarthritis knee_osteoarthritis foot_fracture',
('lower_limb','MRI',''): 'meniscal_tear acl_tear bone_marrow_edema',
('whole_body','PET',''): 'hypermetabolic_lesion',
('breast','MG',''): 'microcalcifications architectural_distortion asymmetry',
('breast','MRI',''): 'breast_enhancing_mass nonmass_enhancement',
('skin','PHOTO',''): 'melanoma basal_cell_carcinoma squamous_cell_carcinoma melanocytic_nevus seborrheic_keratosis',
('colorectal','ENDOSCOPY',''): 'colorectal_mass mucosal_ulcer diverticulum angioectasia',
}
EXPANDED_CATALOG = CATALOG + tuple(Disease(k,k.replace('_',' ').capitalize(),(AnatomyLabel(*a),)) for a,keys in GROUPS.items() for k in keys.split())
assert len({d.id for d in EXPANDED_CATALOG}) == len(EXPANDED_CATALOG)
