"""Version-bound research exports. Never issue a final clinical report."""
import io, json
from xml.sax.saxutils import escape
from .report_versions import digest

NOTICE = 'RESEARCH ONLY - NOT FOR DIAGNOSIS. Clinician review required.'

def checked(snapshot):
    body={k:v for k,v in snapshot.items() if k!='sha256'}
    if digest(body)!=snapshot.get('sha256') or body.get('clinical_enabled') is not False or body['report'].get('clinical_enabled') is not False:
        raise ValueError('Invalid research snapshot')
    return body

def narrative(snapshot):
    b=checked(snapshot); r=b['report']
    lines=[NOTICE, 'Version: '+b['id'], 'Study: '+b['study_id'], 'Created: '+b['created_at'], 'Template: '+r.get('template','General imaging')]
    for f in r['findings']:
        lines.append(f"Candidate: {f['label']} | Volume (mL): {f.get('volume_ml')} | Evidence: {f.get('evidence_id','unavailable')}")
    lines.extend([r['impression'],r.get('limitations',''), 'Research notes: '+b['text'], 'Snapshot SHA-256: '+snapshot['sha256']])
    return '\n'.join(lines)

def fhir(snapshot):
    b=checked(snapshot)
    return {'resourceType':'DiagnosticReport','id':b['id'],'status':'preliminary','code':{'text':'Research imaging candidate report'},'identifier':[{'system':'urn:medicalimaging:report-version','value':b['id']},{'system':'urn:medicalimaging:sha256','value':snapshot['sha256']}], 'issued':b['created_at'],'conclusion':narrative(snapshot)}

def pdf(snapshot):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import A4
    out=io.BytesIO(); styles=getSampleStyleSheet(); story=[]
    for line in narrative(snapshot).splitlines():
        story.extend([Paragraph(escape(line),styles['BodyText']),Spacer(1,6)])
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8); canvas.drawString(36,24,NOTICE); canvas.drawRightString(560,24,str(doc.page))
    SimpleDocTemplate(out,pagesize=A4).build(story,onFirstPage=footer,onLaterPages=footer)
    return out.getvalue()

def dicom_sr(snapshot):
    # Research Basic Text SR, with generated synthetic identifiers; no source DICOM linkage.
    b=checked(snapshot)
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import BasicTextSRStorage, ExplicitVRLittleEndian, generate_uid
    from datetime import datetime, timezone
    meta=FileMetaDataset(); meta.MediaStorageSOPClassUID=BasicTextSRStorage; meta.MediaStorageSOPInstanceUID=generate_uid(); meta.TransferSyntaxUID=ExplicitVRLittleEndian
    ds=FileDataset(None,{},file_meta=meta,preamble=b'\0'*128)
    ds.SOPClassUID=meta.MediaStorageSOPClassUID; ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID=generate_uid(); ds.SeriesInstanceUID=generate_uid(); ds.Modality='SR'; ds.SeriesNumber=1; ds.InstanceNumber=1
    for key in ('PatientName','PatientID','PatientBirthDate','PatientSex','StudyDate','StudyTime','ReferringPhysicianName','StudyID','AccessionNumber','Manufacturer'): setattr(ds,key,'')
    now=datetime.now(timezone.utc); ds.ContentDate=now.strftime('%Y%m%d'); ds.ContentTime=now.strftime('%H%M%S'); ds.TimezoneOffsetFromUTC='+0000'; ds.SpecificCharacterSet='ISO_IR 192'
    ds.CompletionFlag='PARTIAL'; ds.VerificationFlag='UNVERIFIED'; ds.PreliminaryFlag='PRELIMINARY'; ds.ValueType='CONTAINER'; ds.ContinuityOfContent='SEPARATE'
    def code(value,meaning):
        c=Dataset(); c.CodeValue=value; c.CodingSchemeDesignator='99MEDIMG'; c.CodeMeaning=meaning; return c
    ds.ConceptNameCodeSequence=[code('RESEARCH','Research imaging report')]
    item=Dataset(); item.RelationshipType='CONTAINS'; item.ValueType='TEXT'; item.ConceptNameCodeSequence=[code('DRAFT','Research draft')]; item.TextValue=narrative(snapshot); ds.ContentSequence=[item]
    out=io.BytesIO(); ds.save_as(out,enforce_file_format=True); return out.getvalue()
