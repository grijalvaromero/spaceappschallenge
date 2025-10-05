import { Injectable } from '@angular/core';
import { environment } from '../../../environments/environment';
import { HttpClient } from '@angular/common/http';

@Injectable({
  providedIn: 'root'
})
export class DataService {

  uri = environment.appUrl;
  
  constructor(private http: HttpClient) { }
    
  getAll() {return this.http.get(`${this.uri}data`);}
  getNear() {return this.http.get(`${this.uri}nearest`);}
}
