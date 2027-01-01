"""Restricted R4 research exchange; explicit external references only."""
import re
from .integration_clients import Remote

def reference(value, kind):
    if not isinstance(value,str) or not re.fullmatch(kind+r'/[A-Za-z0-9.-]{1,64}',value):
        raise ValueError('Explicit '+kind+' reference required')
    return {'reference':value}

class FhirExchange(Remote):
    def read(self, kind, key):
        if kind not in {'ServiceRequest','ImagingStudy','Observation','Task','DiagnosticReport'}: raise ValueError('Unsupported resource')
        path=reference(kind+'/'+key,kind)['reference']
        result=self.request('GET',path,headers={'Accept':'application/fhir+json'}).json()
        if result.get('resourceType')!=kind or result.get('id')!=key: raise ValueError('Resource mismatch')
        return result
    def publish_result(self,result,*,subject,order,study):
        job=result['referral']; report=dict(result['report'])
        if job.get('clinical_enabled') is not False or job.get('state')!='completed' or report.get('resourceType')!='DiagnosticReport' or report.get('status')!='preliminary': raise ValueError('Completed research result required')
        path=reference('DiagnosticReport/'+report['id'],'DiagnosticReport')['reference']
        report.update(subject=reference(subject,'Patient'),basedOn=[reference(order,'ServiceRequest')],imagingStudy=[reference(study,'ImagingStudy')])
        return self.request('PUT',path,json=report,headers={'Content-Type':'application/fhir+json','Accept':'application/fhir+json'})

    def put_resource(self, resource, *, subject):
        """Explicit R4 resource exchange; no automatic clinical status changes."""
        kind=resource.get('resourceType')
        if kind not in {'ServiceRequest','ImagingStudy','Observation','Task'}: raise ValueError('Unsupported resource')
        field='for' if kind=='Task' else 'subject'
        if resource.get(field)!=reference(subject,'Patient'): raise ValueError('Patient reference mismatch')
        if kind=='Observation' and resource.get('status')!='preliminary': raise ValueError('Research observation must be preliminary')
        path=reference(kind+'/'+resource['id'],kind)['reference']
        return self.request('PUT',path,json=resource,headers={'Content-Type':'application/fhir+json','Accept':'application/fhir+json'})
