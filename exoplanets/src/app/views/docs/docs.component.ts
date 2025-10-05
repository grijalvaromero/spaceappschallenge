import { Component } from '@angular/core';
import { PreloaderComponent } from '../../shared/preloader/preloader.component';
import { HeaderComponent } from '../../shared/header/header.component';

@Component({
  selector: 'app-docs',
   imports: [PreloaderComponent, HeaderComponent],
  templateUrl: './docs.component.html',
  styleUrl: './docs.component.scss'
})
export class DocsComponent {
   loading:boolean =false
}
