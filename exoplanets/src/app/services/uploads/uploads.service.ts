import { Injectable } from '@angular/core';
import { environment } from '../../../environments/environment';
import { HttpClient } from '@angular/common/http';

@Injectable({
  providedIn: 'root'
})
export class UploadsService {
   uri = environment.appUrl;
  
  constructor(private http: HttpClient) { }
    
  getAll() {return this.http.get(`${this.uri}uploads`);}
  loadCSV(id:number) {return this.http.get(`${this.uri}get_csv/${id}`);}
}
