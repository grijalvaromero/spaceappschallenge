import { Component, OnInit } from '@angular/core';
import { MessageService } from 'primeng/api';
import { FileUpload, UploadEvent } from 'primeng/fileupload';
import { ToastModule } from 'primeng/toast';
import { CommonModule } from '@angular/common';
import { environment } from '../../../environments/environment';
import { UploadsService } from '../../services/uploads/uploads.service';
@Component({
  selector: 'app-uploader',
  imports: [FileUpload, ToastModule, CommonModule],
  templateUrl: './uploader.component.html',
  styleUrl: './uploader.component.scss'
})
export class UploaderComponent implements OnInit{
    uploadedFiles: any[] = []; 
    url = environment.appUrl+"upload_csv";
    data:any=[]
    constructor(private messageService: MessageService,private us:UploadsService) {}
    ngOnInit(): void {
     
    }
   
    onUpload(event:any) {
        for(let file of event.files) {
            this.uploadedFiles.push(file);

        }
        this.messageService.add({severity: 'info', summary: 'File Uploaded', detail: ''});
    }
}
