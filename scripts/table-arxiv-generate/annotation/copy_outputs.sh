for dir in */; do
  pdf_name="${dir//./-}"
  # echo "$dir/$pdf_name"
  if [ -d "$dir/$pdf_name" ] && ls "$dir/$pdf_name"/*.html >/dev/null 2>&1; then
    echo $pdf_name
    # cp "$dir/$pdf_name"/*.jpg   ../dataset_test2/images/
    # cp "$dir/$pdf_name"/*.json  ../dataset_test2/word/
    # cp "$dir/$pdf_name"/*.xml   ../dataset_test2/test/
    # cp "$dir/$pdf_name"/*.html  ../dataset_test2/html/
    # cp "$dir/$pdf_name"/*.pdf   ../dataset_test2/pdfs/
  fi
done
# mv ../dataset_test2/images/*viz* ../dataset_test2/viz/ 

# rm ../dataset_test2/test/*annot.xml
# rm ../dataset_test2/test/*outline.xml
# rm ../dataset_test2/test/*metadata.xml
