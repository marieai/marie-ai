# The API checks Restricted enforcement on Pods. Controllers supply the
# Pod name and add the StatefulSet ordinal's volumes before admission.
{apiVersion:"v1",kind:"List",items:[
  .[] | select(.kind=="StatefulSet" or .kind=="Deployment" or .kind=="Job") |
  . as $controller |
  .spec.template | .apiVersion="v1" | .kind="Pod" |
  .metadata.name=($controller.metadata.name+"-0") |
  if $controller.kind=="StatefulSet" then
    .spec.volumes += [$controller.spec.volumeClaimTemplates[]? |
      {name:.metadata.name,persistentVolumeClaim:{
        claimName:(.metadata.name+"-"+$controller.metadata.name+"-0")}}]
  else . end
]}
